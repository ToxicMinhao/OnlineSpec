"""CPU fixtures for bounded work, sealed inputs and failed-job accounting."""

from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.ciod_recipe_search import colocation


def job(start, end, process_start, process_end):
    return {"status": "completed", "training_started_monotonic": start,
            "training_finished_monotonic": end, "started_monotonic": process_start,
            "finished_monotonic": process_end, "elapsed_seconds": process_end - process_start,
            "observed_work": {"logged_presentations": 8, "logged_optimizer_steps": 4},
            "training": {"presentations": 8, "optimizer_steps": 4},
            "startup": {"forwards": 2, "backwards": 2, "seconds": 1.0},
            "restore_seconds": 1.0, "generations": 0, "plan_sha256": "same-plan",
            "physical_gpu": "GPU-fixture", "resource_sampling_errors": []}


class ColocationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ciod-colocation-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.serial = [job(2, 12, 0, 14), job(17, 27, 15, 29)]
        self.concurrent = [job(40, 54, 35, 57), job(40, 54, 35, 57)]

    def test_aggregation_requires_both_training_and_worker_improvement(self):
        report = colocation.summarize_jobs(self.serial, self.concurrent)
        self.assertEqual(report["observed_presentations"], 32)
        self.assertEqual(report["observed_optimizer_steps"], 16)
        self.assertEqual(report["startup_forwards"], 8)
        self.assertEqual(report["startup_backwards"], 8)
        self.assertEqual(report["generations"], 0)
        self.assertEqual(report["serial_training_seconds"], 20)
        self.assertEqual(report["concurrent_training_makespan_seconds"], 14)
        self.assertTrue(report["throughput_improved"])
        self.assertTrue(report["overall_throughput_improved"])
        slower = deepcopy(self.concurrent)
        slower[1]["finished_monotonic"] = 70
        report = colocation.summarize_jobs(self.serial, slower)
        self.assertTrue(report["throughput_improved"])
        self.assertFalse(report["overall_throughput_improved"])

    def test_failed_worker_preserves_partial_cost_without_claiming_complete_work(self):
        failed = {"status": "running", "observed_work": {"logged_presentations": 3,
                                                           "logged_optimizer_steps": 1}}
        report = colocation.summarize_jobs(self.serial, [self.concurrent[0], failed])
        self.assertFalse(report["completed"])
        self.assertTrue(report["unknown_inflight_work_possible"])
        self.assertEqual(report["observed_presentations"], 27)
        self.assertEqual(report["observed_optimizer_steps"], 13)
        self.assertNotIn("throughput_improved", report)

    def test_concurrent_label_cannot_hide_nonoverlapping_training(self):
        with self.assertRaisesRegex(ValueError, "did not overlap"):
            colocation.summarize_jobs(self.serial, [job(40, 50, 35, 51), job(51, 61, 50, 63)])

    def test_serial_control_cannot_overlap(self):
        with self.assertRaisesRegex(ValueError, "Serial control"):
            colocation.summarize_jobs(self.concurrent, self.concurrent)

    def test_long_response_selection_is_deterministic_and_keeps_512_anchors(self):
        rows = [{"record_id": str(i), "context_tokens": 800 + i, "eligible_anchors": 600}
                for i in range(6)]
        rows.append({"record_id": "ineligible", "context_tokens": 4096, "eligible_anchors": 511})
        self.assertEqual([row["record_id"] for row in colocation.select_responses(rows)], ["5", "4", "3", "2"])
        with self.assertRaisesRegex(ValueError, "four retained"):
            colocation.select_responses(rows[:3])

    def make_plan(self):
        checkpoint = self.root / "event-004/checkpoint"
        checkpoint.mkdir(parents=True)
        for name in ("model.safetensors", "recovery.pt", "config.json"):
            (checkpoint / name).write_bytes(b"qualification fixture")
        collection = checkpoint.parent / "collection"
        collection.mkdir()
        entries = []
        for index in range(5):
            directory = collection / str(index)
            directory.mkdir()
            response = {"record_id": f"session:r{index}", "session_id": "session",
                        "request_index": index, "checkpoint_id": "E3", "purpose": "serving",
                        "prompt_ids": [3] * (100 + index), "response_ids": [4] * 600 + [2],
                        "finish_reason": "eos", "stop_token_ids": [2], "max_new_tokens": 2048,
                        "metadata": {"request_id": f"r{index}"}}
            colocation.write_json(directory / "response.json", response)
            (directory / "features.pt").write_bytes(b"feature fixture")
            entries.append({"response": str(directory / "response.json"),
                            "features": str(directory / "features.pt")})
        colocation.write_json(collection / "manifest.json", entries)
        colocation.write_json(collection / "result.json", {"feedback_manifest": str(collection / "manifest.json")})
        colocation.write_json(checkpoint.parent / "result.json", {
            "status": "completed", "event": 4, "published_draft": str(checkpoint),
            "collection_path": str(collection / "result.json")})
        template = Path(colocation.__file__).parent / "configurations/parent.toml"
        config = self.root / "parent.toml"
        config.write_bytes(template.read_bytes())
        output = self.root / "PLAN.json"
        with patch.object(colocation, "source_binding", return_value={"fixture": True}):
            plan = colocation.prepare_plan(config, checkpoint, output)
        return plan, output

    def test_prepare_uses_actual_config_and_response_schemas(self):
        plan, output = self.make_plan()
        self.assertEqual(plan["configuration"]["training"]["passes_per_event"], 2)
        self.assertEqual([row["source_record_id"] for row in plan["responses"]], ["r4", "r3", "r2", "r1"])
        self.assertEqual(plan["total_four_clones"]["presentations"], 32)
        self.assertTrue(all(row["eligible_anchors"] == 600 for row in plan["responses"]))
        self.assertEqual(colocation.read_json(output), plan)
        with self.assertRaises(FileExistsError):
            colocation.prepare_plan(Path(plan["config"]["path"]), Path(plan["checkpoint"]), output)

    def test_native_input_loading_accepts_sealed_paths_without_running_gpu(self):
        plan, _ = self.make_plan()
        output = self.root / "clone"
        output.mkdir()
        recovery = {"progress": {"events": [{"event": i} for i in range(1, 5)],
                                  "optimizer_steps": 512, "presentations": 1024},
                    "predictor_history": {"fixture": True}}
        model = Mock()
        model.named_parameters.return_value = []
        history = SimpleNamespace(candidate=object(), version="P4", to_dict=lambda: {})
        receipt = {"physical_gpu": "GPU-fixture"}
        with ExitStack() as stack:
            stack.enter_context(patch.object(colocation, "source_binding", return_value={"fixture": True}))
            stack.enter_context(patch("graduate.training.checkpoint.read_checkpoint", return_value=recovery))
            stack.enter_context(patch("graduate.training.predictor.PredictorHistory.from_dict", return_value=history))
            stack.enter_context(patch("graduate.training.batches.read_feature_layout", return_value=object()))
            feedback = stack.enter_context(patch("graduate.training.batches.load_feedback", return_value=object()))
            stack.enter_context(patch("graduate.training.model.load_model", return_value=model))
            stack.enter_context(patch("graduate.training.trainer.make_optimizer", return_value=Mock()))
            stack.enter_context(patch("graduate.training.continuation.FrozenPredictor", return_value=object()))
            train = stack.enter_context(patch.object(colocation, "train_clone", return_value={}))
            stack.enter_context(patch("torch.save"))
            colocation.run_native(plan, output, receipt, SimpleNamespace(), None, 1,
                                  self.root / "phases", 2)
        self.assertEqual(feedback.call_count, 4)
        self.assertTrue(all(isinstance(call.args[1], Path) for call in feedback.call_args_list))
        self.assertEqual([call.args[0].record_id for call in feedback.call_args_list],
                         ["session:r4", "session:r3", "session:r2", "session:r1"])
        self.assertEqual(train.call_args.args[4].training.passes_per_event, 2)
        self.assertIn("comparison_state_save_seconds", receipt)

    def test_failure_receipt_keeps_completed_rows_and_partial_tail(self):
        plan = self.root / "PLAN.json"
        colocation.write_json(plan, {})
        sampler = SimpleNamespace(thread=Mock(), close=Mock(), errors=[])

        def fail(_, output, *args):
            (output / "presentations.jsonl").write_text('{"optimizer_step": 1}\n{"incomplete":')
            raise RuntimeError("fixture failure")

        with patch.object(colocation, "ResourceSampler", return_value=sampler), \
                patch.object(colocation, "run_native", side_effect=fail), \
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-fixture"}):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                colocation.worker(plan, self.root / "failed", phase_directory=self.root / "phases")
        receipt = colocation.read_json(self.root / "failed/receipt.json")
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["observed_work"]["logged_optimizer_steps"], 1)
        self.assertTrue(receipt["observed_work"]["partial_log_line"])
        self.assertGreaterEqual(receipt["elapsed_seconds"], 0)

    def test_barrier_timeout_does_not_start_work(self):
        with self.assertRaises(TimeoutError):
            colocation.wait_for_start(self.root / "absent", 0)


if __name__ == "__main__":
    unittest.main()
