"""CPU tests for scope, preserved failures, native intervals and overlap."""

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.cross_gpu_latency import runner


def fixed_plan():
    schedule = []
    for pair in range(1, 5):
        order = ([('A0E12', 'idle'), ('A3E12', 'busy'), ('A0E12', 'busy'), ('A3E12', 'idle')]
                 if pair % 2 else
                 [('A0E12', 'busy'), ('A3E12', 'idle'), ('A0E12', 'idle'), ('A3E12', 'busy')])
        for checkpoint, condition in order:
            schedule.append(dict(id=f"b{len(schedule) + 1:02d}", pair=pair,
                                 checkpoint=checkpoint, condition=condition))
    return dict(schema_version=1, warmups=2, foreground_requests=64, background_max_requests=128,
                background_checkpoint="A0E12", foreground_gpu=runner.FIXED_GPUS[0],
                background_gpu=runner.FIXED_GPUS[1], timeout_seconds=7200,
                telemetry_interval_seconds=1, storage_reserve_bytes=400_000_000_000,
                peak_write_bytes=5_000_000_000, source_root="/source", output_root="/output",
                config="/config.toml", prepared_panel="/panel.json", schedule=schedule,
                checkpoints={key: {"path": f"/{key}", "references": f"/{key}.json"}
                             for key in ("A0E12", "A3E12")},
                input_sha256={key: "0" * 64 for key in
                              ("/config.toml", "/panel.json", "/A0E12.json", "/A3E12.json")},
                source_sha256={"experiments/cross_gpu_latency/runner.py": "0" * 64})


class PlanTests(unittest.TestCase):
    def test_balanced_fixed_schedule(self):
        plan = runner.validate_plan(fixed_plan())
        self.assertEqual(sum(row["condition"] == "busy" for row in plan["schedule"]), 8)
        self.assertEqual(16 * plan["foreground_requests"], 1024)
        self.assertEqual((16 + 8) * plan["warmups"], 48)

    def test_scope_changes_rejected(self):
        for key, value in (("warmups", 3), ("background_max_requests", 129),
                           ("timeout_seconds", 7201), ("foreground_gpu", runner.FIXED_GPUS[1]),
                           ("storage_reserve_bytes", 399_000_000_000)):
            plan = fixed_plan()
            plan[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.validate_plan(plan)

    def test_order_and_duplicate_block_rejected(self):
        plan = fixed_plan()
        plan["schedule"][0], plan["schedule"][1] = plan["schedule"][1], plan["schedule"][0]
        with self.assertRaises(ValueError):
            runner.validate_plan(plan)
        plan = fixed_plan()
        plan["schedule"][1]["id"] = plan["schedule"][0]["id"]
        with self.assertRaises(ValueError):
            runner.validate_plan(plan)

    def test_missing_reference_binding_rejected(self):
        plan = fixed_plan()
        del plan["input_sha256"]["/A0E12.json"]
        with self.assertRaises(ValueError):
            runner.validate_plan(plan)


class NativeObservationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "generation_config.json").write_text(json.dumps({"eos_token_id": 7}))
        self.config = SimpleNamespace(models=SimpleNamespace(draft=self.root / "draft", target=self.root),
                                      serving=SimpleNamespace(max_new_tokens=8, block_size=16))
        self.request = SimpleNamespace(record_id="request1")
        self.trace = [{"anchor_token": 5, "draft_tokens": [6], "target_argmax": [6, 7],
                       "verify_size": 2, "output_start": 0, "committed_progress": 2,
                       "accepted_draft_tokens": 1, "committed_tokens": [6, 7]}]
        self.reference = dict(checkpoint=str(self.config.models.draft), record_id="request1",
                              prompt_ids=[1, 2], response_ids=[5, 6, 7], finish_reason="eos",
                              output_tokens=3, verification_calls=1, accepted_draft_tokens=1,
                              committed_progress=2)
        trace = self.trace

        class FakeGenerator:
            def __init__(self):
                self.engine = SimpleNamespace(generate=lambda: time.sleep(0.001))
                self.runtime, self.peak_cuda_bytes = {"fake": True}, 0
                self.capture_arguments = []

            def generate(self, prompt, *, capture):
                self.capture_arguments.append(capture)
                started = time.perf_counter()
                self.engine.generate()
                return SimpleNamespace(response_ids=[5, 6, 7], finish_reason="eos", trace=trace,
                                       native_generation_seconds=time.perf_counter() - started)

        self.generator = FakeGenerator()

    def tearDown(self):
        self.temporary.cleanup()

    def observer(self, reference=None):
        return runner.ObservedGenerator(self.generator, self.config, [(self.request, [1, 2])],
                                        {"request1": self.reference if reference is None else reference},
                                        self.root, time.monotonic() + 60, self.root / "ABORT.json")

    def test_exact_native_interval_and_capture_false(self):
        observer = self.observer()
        observer.generate([1, 2], capture=False)
        row = runner.read_json(self.root / "observations/0000.json")
        self.assertEqual(row["status"], "completed")
        self.assertTrue(row["valid"])
        self.assertEqual(self.generator.capture_arguments, [False])
        self.assertLessEqual(row["outer_start"], row["native_interval"]["start"])
        self.assertLess(row["native_interval"]["start"], row["native_interval"]["end"])
        self.assertLessEqual(row["native_interval"]["end"], row["outer_end"])

    def test_historical_count_mismatch_preserves_raw(self):
        reference = {**self.reference, "verification_calls": 2}
        observer = self.observer(reference)
        with self.assertRaisesRegex(ValueError, "historical verification_calls"):
            observer.generate([1, 2])
        row = runner.read_json(self.root / "observations/0000.json")
        self.assertEqual(row["response_ids"], [5, 6, 7])
        self.assertEqual(row["trace"], self.trace)
        self.assertEqual(row["status"], "failed")
        self.assertFalse(row["valid"])
        self.assertEqual(len(observer.rows), 1)

    def test_native_trace_failure_preserves_raw(self):
        self.trace[0]["committed_tokens"] = [6, 8]
        observer = self.observer()
        with self.assertRaisesRegex(ValueError, "prefix/commit mismatch"):
            observer.generate([1, 2])
        row = runner.read_json(self.root / "observations/0000.json")
        self.assertEqual(row["response_ids"], [5, 6, 7])
        self.assertEqual(row["trace"][0]["committed_tokens"], [6, 8])
        self.assertEqual(row["status"], "failed")

    def test_failed_native_api_keeps_interval_and_unknown_output(self):
        def fail():
            raise RuntimeError("native failure")
        self.generator.engine.generate = fail
        observer = self.observer()
        with self.assertRaisesRegex(RuntimeError, "native failure"):
            observer.generate([1, 2])
        row = runner.read_json(self.root / "observations/0000.json")
        self.assertIsNotNone(row["native_interval"]["error"])
        self.assertNotIn("response_ids", row)
        self.assertEqual(row["status"], "failed")

    def test_abort_deadline_and_capture_do_not_generate(self):
        observer = self.observer()
        with self.assertRaises(ValueError):
            observer.generate([1, 2], capture=True)
        observer.deadline = time.monotonic() - 1
        with self.assertRaises(TimeoutError):
            observer.generate([1, 2])
        observer.deadline = time.monotonic() + 1
        (self.root / "ABORT.json").touch()
        with self.assertRaises(RuntimeError):
            observer.generate([1, 2])
        self.assertEqual(self.generator.capture_arguments, [])


class OverlapTests(unittest.TestCase):
    @staticmethod
    def row(start, end, phase):
        return {"phase": phase, "native_interval": {"start": start, "end": end, "error": None}}

    def test_union_does_not_double_count(self):
        self.assertEqual(runner.union_seconds([(1, 4), (2, 3), (3, 6), (9, 10)]), 6)

    def test_envelope_and_true_overlap_separate(self):
        fg = [self.row(index, index + 0.5, "foreground") for index in range(64)]
        bg = [self.row(-1, 10, "background"), self.row(20, 64, "background")]
        result = runner.overlap_report(fg, bg)
        self.assertTrue(result["all_foreground_native_intervals_inside_background_envelope"])
        self.assertAlmostEqual(result["native_api_overlap_fraction"], 54 / 64)
        uncovered = runner.overlap_report(fg, [self.row(0.1, 64, "background")])
        self.assertFalse(uncovered["all_foreground_native_intervals_inside_background_envelope"])

    def test_warmup_intervals_excluded(self):
        fg = [self.row(index, index + 0.5, "foreground") for index in range(64)]
        fg.append(self.row(-100, 1000, "warmup"))
        result = runner.overlap_report(fg, [self.row(-1, 64, "background")])
        self.assertEqual(result["native_api_overlap_fraction"], 1)

    def test_incomplete_or_failed_overlap_not_usable(self):
        with self.assertRaises(ValueError):
            runner.overlap_report([self.row(1, 2, "foreground")], [self.row(0, 3, "background")])

    def test_stop_requires_api_envelope_to_cover_foreground_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stop, end = root / "STOP.json", root / "END.json"
            end.write_text(json.dumps({"monotonic": 10}))
            rows = [self.row(1, 9, "background")]
            self.assertFalse(runner.background_can_stop(stop, end, rows))
            stop.touch()
            self.assertFalse(runner.background_can_stop(stop, end, rows))
            rows.append(self.row(9.5, 10, "background"))
            self.assertTrue(runner.background_can_stop(stop, end, rows))
            self.assertFalse(runner.background_can_stop(stop, root / "missing.json", rows))


class ControllerTests(unittest.TestCase):
    def test_complete_schedule_startup_order_and_coordination(self):
        """Simulate all sixteen blocks without CUDA or real worker subprocesses."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = fixed_plan()
            plan.update(output_root=str(root / "run"), source_root=str(root))
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan))
            launches = []
            processes = []

            class FakeProcess:
                def __init__(self, command, **kwargs):
                    self.pid = 1000 + len(processes)
                    self.returncode = None
                    self.role = command[command.index("--role") + 1]
                    self.block = command[command.index("--block") + 1]
                    self.directory = Path(plan["output_root"]) / "blocks" / self.block / self.role
                    self.directory.mkdir()
                    runner.mark(self.directory / "READY.json")
                    launches.append((self.block, self.role))
                    processes.append(self)

                def poll(self):
                    if self.returncode is not None or not (self.directory / "GO.json").exists():
                        return self.returncode
                    other = self.directory.parent / "foreground"
                    if self.role == "background":
                        # GO must follow foreground readiness, never overlap its initialization.
                        assert (other / "READY.json").exists()
                        if not (self.directory / "ACTIVE.json").exists():
                            runner.mark(self.directory / "ACTIVE.json")
                        if not (self.directory / "STOP.json").exists():
                            return None
                        rows = [OverlapTests.row(0, time.monotonic() + 100, "background")]
                    else:
                        background = self.directory.parent / "background"
                        if background.exists():
                            assert (background / "ACTIVE.json").exists()
                        now = time.monotonic()
                        rows = [OverlapTests.row(now, now + 0.001, "foreground") for _ in range(64)]
                    for index, row in enumerate(rows):
                        runner.write_json(self.directory / "observations" / f"{index:04d}.json", row)
                    runner.write_json(self.directory / "receipt.json", {"status": "completed"})
                    runner.mark(self.directory / "END.json")
                    self.returncode = 0
                    return 0

            snapshot = {"monotonic": time.monotonic(), "gpus": [{"uuid": value} for value in runner.FIXED_GPUS], "jobs": []}
            with patch.object(runner, "check_bindings", return_value={}), \
                    patch.object(runner, "smi_snapshot", return_value=snapshot), \
                    patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(free=800_000_000_000)), \
                    patch.object(runner.subprocess, "Popen", FakeProcess), \
                    patch.object(runner.time, "sleep"):
                runner.controller(plan_path)
            receipt = runner.read_json(root / "run/receipt.json")
            self.assertEqual(receipt["status"], "completed")
            self.assertEqual(receipt["plan_sha256"], runner.sha256(root / "run/plan.json"))
            self.assertEqual(len(launches), 24)
            for block in plan["schedule"]:
                roles = [role for identity, role in launches if identity == block["id"]]
                self.assertEqual(roles, ["background", "foreground"] if block["condition"] == "busy" else ["foreground"])
            self.assertTrue(all(metadata["exit_code"] == 0 for block in receipt["blocks"]
                                for metadata in block["workers"].values()))


class ProcessSafetyTests(unittest.TestCase):
    def snapshot(self):
        return {"gpus": [{"uuid": value} for value in runner.FIXED_GPUS],
                "jobs": [{"pid": "123", "gpu_uuid": runner.FIXED_GPUS[0]}]}

    def test_unknown_gpu_job_rejected_without_signal(self):
        with patch.object(runner.os, "getpgid", return_value=456), patch.object(runner.os, "killpg") as kill:
            with self.assertRaisesRegex(RuntimeError, "Unknown GPU process"):
                runner.check_jobs(self.snapshot(), [SimpleNamespace(pid=999)])
            kill.assert_not_called()

    def test_invisible_pid_fails_closed(self):
        with patch.object(runner.os, "getpgid", side_effect=ProcessLookupError):
            with self.assertRaisesRegex(RuntimeError, "not verifiably owned"):
                runner.check_jobs(self.snapshot(), [SimpleNamespace(pid=999)])

    def test_only_owned_group_accepted(self):
        with patch.object(runner.os, "getpgid", return_value=999):
            runner.check_jobs(self.snapshot(), [SimpleNamespace(pid=999)])
            with self.assertRaises(RuntimeError):
                runner.check_jobs(self.snapshot())


if __name__ == "__main__":
    unittest.main()
