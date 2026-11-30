"""CPU native-engine boundary tests; no CUDA imports, model loads or workers."""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from graduate.feedback.records import ResponseRecord
from graduate.config.settings import ServingSettings
from graduate.serving.engine import SGLangGenerator, load_generator


class EngineDouble:
    created = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []
        self.output = {"output_ids": [5, 6, 9], "meta_info": {"finish_reason": {"type": "stop"}}}
        self.trace = [{"accepted_draft_tokens": 1, "committed_progress": 2}]
        self.prefill_forwards = 1
        self.generate_error = None
        self.save_error = None
        self.shutdown_error = None
        self.capture_mismatch = False
        self.shutdown_count = 0
        self.created.append(self)

    def generate(self, **kwargs):
        self.calls.append(("generate", deepcopy(kwargs)))
        if self.generate_error:
            raise self.generate_error
        return deepcopy(self.output)

    def collective_rpc(self, method, **kwargs):
        self.calls.append((method, deepcopy(kwargs)))
        if method == "graduate_finish":
            Path(kwargs["trace_path"]).write_text(json.dumps({
                "response_ids": [8] if self.capture_mismatch else kwargs["response_ids"],
                "trace": self.trace, "prefill_forwards": self.prefill_forwards, "peak_cuda_bytes": 1024,
                "runtime": {"target_attention_backend": "fa3"},
            }))
        elif method == "graduate_save_feedback":
            if self.save_error:
                raise self.save_error
            path = Path(kwargs["outputfile"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"CPU test packet")
            path.with_suffix(".json").write_text(json.dumps({
                "peak_cuda_bytes": 2048, "label_binding": {"record_id": "response"},
                "terminal_forward_count": 1, "terminal_input_rows": 5,
                "retained_terminal_rows": 1,
            }))

    def shutdown(self):
        self.shutdown_count += 1
        if self.shutdown_error:
            raise self.shutdown_error


class TokenizerManagerDouble:
    def __init__(self, processes):
        self._subprocess_watchdog = SimpleNamespace(_processes=processes, stop=Mock())
        self.mm_processor = SimpleNamespace(shutdown=Mock())
        self.cuda_vmm_feature_transport = SimpleNamespace(shutdown=Mock())


class LifecycleEngineDouble(EngineDouble):
    startup_error = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tokenizer_manager = None
        _, schedulers = self._launch_scheduler_processes()
        detokenizers, _ = self._launch_detokenizer_subprocesses()
        self.workers = schedulers + detokenizers
        if self.startup_error is not None:
            raise self.startup_error
        self.tokenizer_manager = TokenizerManagerDouble(self.workers)
        self.send_to_rpc = Mock()
        self._weight_cache_daemon_procs = []
        self._terminate_weight_cache_daemons = Mock()

    @classmethod
    def _launch_scheduler_processes(cls):
        process = Mock(pid=101)
        process.is_alive.return_value = True
        return None, [process]

    @classmethod
    def _launch_detokenizer_subprocesses(cls):
        process = Mock(pid=102)
        process.is_alive.return_value = True
        return [process], ["detokenizer"]


def scheduler_double(*args, **kwargs):
    pass


def configuration(root):
    return SimpleNamespace(
        models=SimpleNamespace(target=root / "target", draft=root / "draft"),
        serving=ServingSettings(runtime="sglang", attention_backend="fa3", greedy=True,
                                concurrency=1, cuda_graphs=True, block_size=16,
                                context_limit=4096, max_new_tokens=3, memory_fraction=0.88,
                                chunked_prefill_tokens=8192, cuda_graph_max_batch_size=8,
                                parameter_dtype="bfloat16"),
    )


def response_record():
    return ResponseRecord(
        record_id="response", session_id="session", request_index=0, checkpoint_id="draft",
        purpose="serving", prompt_ids=[2, 3], response_ids=[5, 6, 9],
        finish_reason="eos", stop_token_ids=[9], max_new_tokens=3,
    )


class GenerationBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="graduate-native-boundary-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = configuration(self.root)
        self.engine = EngineDouble()
        self.generator = SGLangGenerator(self.engine, self.config, [9], {}, self.root / "native")
        self.addCleanup(self.generator.close)

    def generate(self, capture=True):
        return self.generator.generate([2, 3], capture=capture)

    def test_exact_tokens_greedy_parameters_and_capture_rpc_order(self):
        prompt = [2, 3]
        result = self.generator.generate(prompt)
        self.assertEqual(prompt, [2, 3])
        self.assertEqual(result.response_ids, [5, 6, 9])
        self.assertEqual(result.finish_reason, "eos")
        self.assertEqual(result.trace, self.engine.trace)
        self.assertEqual(result.prefill_forwards, 1)
        self.assertEqual([name for name, _ in self.engine.calls],
                         ["graduate_begin", "generate", "graduate_finish"])
        self.assertEqual(self.engine.calls[0][1], {"prompt_ids": prompt, "capture": True})
        self.assertEqual(self.engine.calls[1][1], {
            "input_ids": prompt, "sampling_params": {
                "temperature": 0.0, "top_p": 1.0, "top_k": 1, "max_new_tokens": 3,
                "stop_token_ids": [9], "ignore_eos": False,
            },
        })
        self.assertEqual(self.generator.peak_cuda_bytes, 1024)
        result.capture.save(response_record(), self.root / "features.pt")
        preparation = json.loads((self.root / "features.json").read_text())
        self.assertEqual(preparation["label_binding"], {"record_id": "response"})
        self.assertEqual(self.generator.peak_cuda_bytes, 2048)
        self.assertEqual(self.engine.calls[-1][0], "graduate_save_feedback")
        self.assertEqual(self.engine.calls[-1][1]["record"], response_record().model_dump(mode="json"))

    def test_observed_prefill_count_survives_native_result_transport(self):
        self.engine.prefill_forwards = 3
        result = self.generate(capture=False)
        self.assertEqual(result.prefill_forwards, 3)
        raw = json.loads((self.generator.control_dir / "000000.json").read_text())
        self.assertEqual(raw["prefill_forwards"], 3)

    def test_evaluation_has_no_save_rpc_and_allows_next_request(self):
        first, second = self.generate(capture=False), self.generate(capture=False)
        self.assertIsNone(first.capture)
        self.assertIsNone(second.capture)
        self.assertEqual(first.response_ids, second.response_ids)
        finishes = [args for name, args in self.engine.calls if name == "graduate_finish"]
        self.assertNotEqual(finishes[0]["trace_path"], finishes[1]["trace_path"])
        self.assertNotIn("graduate_save_feedback", [name for name, _ in self.engine.calls])

    def test_pending_capture_cannot_be_overwritten_or_saved_twice(self):
        result = self.generate()
        with self.assertRaisesRegex(RuntimeError, "pending feedback"):
            self.generate()
        result.capture.save(response_record(), self.root / "features.pt")
        with self.assertRaisesRegex(RuntimeError, "already been saved"):
            result.capture.save(response_record(), self.root / "other.pt")
        self.generate(capture=False)

    def test_native_failure_propagates_and_context_closes_owned_engine(self):
        self.engine.generate_error = RuntimeError("native forward failed")
        control_directory = self.generator.control_dir
        with self.assertRaisesRegex(RuntimeError, "native forward failed"):
            with self.generator:
                self.generate()
        self.assertEqual(self.engine.shutdown_count, 1)
        self.assertTrue(control_directory.exists())
        self.assertNotIn("graduate_finish", [name for name, _ in self.engine.calls])

    def test_capture_mismatch_fails_instead_of_rewriting_engine_output(self):
        self.engine.capture_mismatch = True
        with self.assertRaisesRegex(ValueError, "token IDs differ"):
            self.generate()
        self.generator.close()
        raw = json.loads((self.generator.control_dir / "000000-engine.json").read_text())
        self.assertEqual(raw, self.engine.output)
        self.assertEqual(json.loads((self.generator.control_dir / "000000.json").read_text())["response_ids"], [8])

    def test_only_native_eos_or_complete_cap_are_accepted(self):
        for ids, reason in [([], "length"), ([5], "stop"), ([5], "length"),
                            ([5, 9, 6], "stop"), ([5, -1, 9], "stop"),
                            ([5, 6, 9], "length"), ([5, 6, 7, 8], "length")]:
            with self.subTest(ids=ids, reason=reason):
                self.engine.output = {"output_ids": ids, "meta_info": {"finish_reason": {"type": reason}}}
                with self.assertRaises(ValueError):
                    self.generate(capture=False)
        self.engine.output = {"output_ids": [5, 6, 7], "meta_info": {"finish_reason": {"type": "length"}}}
        self.assertEqual(self.generate(capture=False).finish_reason, "length")

    def test_invalid_inputs_fail_before_native_work(self):
        for prompt in ([], [True], [-1], [2.0], [2] * self.config.serving.context_limit):
            with self.subTest(prompt_length=len(prompt)):
                with self.assertRaises(ValueError):
                    self.generator.generate(prompt)
        self.assertEqual(self.engine.calls, [])

    def test_context_reserve_rejects_before_rpc_and_preserves_full_output_budget(self):
        self.config.serving = self.config.serving.model_copy(update={"max_new_tokens": 2048})
        for prompt_length in (2047, 2048):
            with self.subTest(prompt_length=prompt_length):
                with self.assertRaisesRegex(ValueError, "native prompt/output limits"):
                    self.generator.generate([2] * prompt_length, capture=False)
                self.assertEqual(self.engine.calls, [])
                self.assertEqual(self.generator._request_index, 0)
                self.assertEqual(list(self.generator.control_dir.iterdir()), [])

        self.engine.output = {
            "output_ids": [5] * 2048, "meta_info": {"finish_reason": {"type": "length"}},
        }
        result = self.generator.generate([2] * 2046, capture=False)
        self.assertEqual(result.response_ids, [5] * 2048)
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(self.engine.calls[1][1]["sampling_params"]["max_new_tokens"], 2048)

    def test_small_output_cap_obeys_prompt_only_limit_before_rpc(self):
        for prompt_length in (4090, 4091):
            with self.subTest(prompt_length=prompt_length):
                with self.assertRaisesRegex(ValueError, "native prompt/output limits"):
                    self.generator.generate([2] * prompt_length, capture=False)
                self.assertEqual(self.engine.calls, [])
                self.assertEqual(self.generator._request_index, 0)
        result = self.generator.generate([2] * 4089, capture=False)
        self.assertEqual(result.response_ids, [5, 6, 9])
        self.assertEqual(self.engine.calls[1][1]["sampling_params"]["max_new_tokens"], 3)

    def test_save_failure_remains_visible_and_capture_is_not_reused(self):
        result = self.generate()
        self.engine.save_error = RuntimeError("native teacher failed")
        with self.assertRaisesRegex(RuntimeError, "native teacher failed"):
            result.capture.save(response_record(), self.root / "features.pt")
        with self.assertRaisesRegex(RuntimeError, "pending feedback"):
            self.generate()

    def test_shutdown_failure_preserves_raw_control_files(self):
        self.generate(capture=False)
        control_directory = self.generator.control_dir
        self.engine.shutdown_error = RuntimeError("shutdown failed")
        with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
            self.generator.close()
        self.assertTrue((control_directory / "000000.json").is_file())
        self.assertTrue((control_directory / "000000-engine.json").is_file())
        self.generator.close()
        self.assertEqual(self.engine.shutdown_count, 1)


class NativeLoaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = configuration(self.root)
        self.config.models.target.mkdir()
        self.config.models.draft.mkdir()
        (self.config.models.target / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
        (self.config.models.target / "generation_config.json").write_text(json.dumps({"eos_token_id": [9, 10]}))
        (self.config.models.draft / "config.json").write_text(json.dumps({
            "architectures": ["DFlashDraftModel"], "block_size": 16,
        }))
        self.compiler = self.root / "cuda"
        (self.compiler / "bin").mkdir(parents=True)
        (self.compiler / "bin" / "nvcc").touch()
        modules = {name: ModuleType(name) for name in [
            "sglang", "sglang.srt", "sglang.srt.entrypoints", "sglang.srt.entrypoints.engine",
            "graduate.serving.capture",
        ]}
        native = modules["sglang.srt.entrypoints.engine"]
        native.Engine = LifecycleEngineDouble
        native.TokenizerManager = TokenizerManagerDouble
        native.kill_process_tree = self.kill = Mock()
        modules["graduate.serving.capture"].run_scheduler_process = scheduler_double
        versions = {"sglang": "0.5.18", "sglang-kernel": "0.4.6.post1",
                    "torch": "2.13.0", "transformers": "5.12.1"}
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch("graduate.serving.engine.version", side_effect=versions.__getitem__))
        self.enterContext(patch.dict(os.environ, {
            "CUDA_HOME": str(self.compiler), "CUDA_PATH": str(self.compiler), "PATH": "/old/bin",
        }))
        self.unregister = self.enterContext(patch("graduate.serving.engine.atexit.unregister"))

    def load(self):
        return load_generator(self.config, self.root / "native")

    def test_loader_pins_native_worker_memory_and_compiler_settings(self):
        with self.load() as generator:
            engine = generator.engine
            self.assertIs(engine.run_scheduler_process_func, scheduler_double)
            self.assertEqual(generator.stop_token_ids, [9, 10])
            self.assertEqual(os.environ["PATH"].split(os.pathsep)[0], str(self.compiler / "bin"))
            self.assertEqual(engine.kwargs["attention_backend"], "fa3")
            self.assertEqual(engine.kwargs["speculative_draft_attention_backend"], "fa3")
            self.assertEqual(engine.kwargs["speculative_algorithm"], "DFLASH")
            self.assertEqual(engine.kwargs["speculative_num_draft_tokens"], 16)
            self.assertEqual(engine.kwargs["max_running_requests"], 1)
            self.assertTrue(engine.kwargs["disable_overlap_schedule"])
            self.assertTrue(engine.kwargs["disable_radix_cache"])
            self.assertEqual(engine.kwargs["mem_fraction_static"], 0.88)
            self.assertEqual(engine.kwargs["max_total_tokens"], 4224)
            self.assertEqual(engine.kwargs["cuda_graph_backend_decode"], "full")
            self.assertEqual(engine.kwargs["cuda_graph_max_bs_decode"], 8)
            self.assertEqual(engine.kwargs["chunked_prefill_size"], 8192)
            self.assertEqual(engine.kwargs["dtype"], "bfloat16")
            self.assertEqual(generator.runtime["max_total_tokens"], 4224)
        self.assertTrue(engine._graduate_closed)

    def test_shutdown_reaps_only_owned_workers_and_is_idempotent(self):
        generator = self.load()
        engine = generator.engine
        manager, rpc = engine.tokenizer_manager, engine.send_to_rpc
        daemons = engine._weight_cache_daemon_procs = [Mock(pid=103)]
        order = Mock()
        order.attach_mock(manager._subprocess_watchdog.stop, "stop")
        order.attach_mock(self.kill, "kill")
        generator.close()
        engine.shutdown()
        self.assertEqual(self.kill.call_args_list, [
            call(101, include_parent=True, wait_timeout=60),
            call(102, include_parent=True, wait_timeout=60),
        ])
        self.assertEqual(order.mock_calls[0], call.stop())
        for worker in engine.workers:
            worker.join.assert_called_once_with(timeout=60)
        rpc.close.assert_called_once_with(linger=0)
        self.assertIsNone(engine.send_to_rpc)
        engine._terminate_weight_cache_daemons.assert_called_once_with(daemons)
        self.assertEqual(engine._weight_cache_daemon_procs, [])
        manager.mm_processor.shutdown.assert_called_once_with()
        manager.cuda_vmm_feature_transport.shutdown.assert_called_once_with()
        self.unregister.assert_called_once_with(engine.shutdown)

    def test_failed_startup_cleans_spawned_workers_before_watchdog_exists(self):
        failure = RuntimeError("model loading failed")
        with patch.object(LifecycleEngineDouble, "startup_error", failure):
            with self.assertRaises(RuntimeError) as caught:
                self.load()
        self.assertIs(caught.exception, failure)
        engine = LifecycleEngineDouble.created[-1]
        self.assertIsNone(engine.tokenizer_manager)
        self.assertEqual([item.args[0] for item in self.kill.call_args_list], [101, 102])
        for worker in engine.workers:
            worker.join.assert_called_once_with(timeout=60)
        self.unregister.assert_called_once_with(engine.shutdown)

    def test_failed_shutdown_preserves_exit_cleanup_and_releases_transport(self):
        generator = self.load()
        engine = generator.engine
        self.kill.side_effect = RuntimeError("worker did not exit")
        with self.assertRaisesRegex(RuntimeError, "worker did not exit"):
            generator.close()
        self.assertFalse(engine._graduate_closed)
        self.unregister.assert_not_called()
        engine.tokenizer_manager.cuda_vmm_feature_transport.shutdown.assert_called_once_with()
        self.kill.side_effect = None
        engine.shutdown()
        self.assertTrue(engine._graduate_closed)
        self.unregister.assert_called_once_with(engine.shutdown)

    def test_unqualified_runtime_version_fails_before_startup(self):
        with patch("graduate.serving.engine.version", return_value="0.5.17"):
            with self.assertRaisesRegex(ValueError, "0.5.18"):
                load_generator(None, Path("unused"))

    def test_invalid_target_eos_ids_fail_before_engine_startup(self):
        created_before = len(LifecycleEngineDouble.created)
        path = self.config.models.target / "generation_config.json"
        for stops in ([], [True], [-1], [9.0]):
            with self.subTest(stops=stops):
                path.write_text(json.dumps({"eos_token_id": stops}))
                with self.assertRaisesRegex(ValueError, "Target EOS IDs"):
                    self.load()
        self.assertEqual(len(LifecycleEngineDouble.created), created_before)


if __name__ == "__main__":
    unittest.main()
