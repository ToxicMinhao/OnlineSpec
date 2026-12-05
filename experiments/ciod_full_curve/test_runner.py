"""CPU orchestration checks; native execution and feature deletion are mocked."""

from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.ciod_full_curve import runner
from experiments.ciod_recipe_search.tests.test_runtime import configuration
from graduate.storage import write_json


class FullCurveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ciod-full-curve-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = configuration(self.root)
        self.config = self.config.model_copy(update={
            "online": self.config.online.model_copy(update={"events": 58}),
            "training": self.config.training.model_copy(update={"learning_rate": 1.5e-4}),
        })
        self.requests = [(SimpleNamespace(record_id=f"dev-{i}"), [i]) for i in range(256)]
        self.enterContext(patch.object(runner, "check_storage"))

    def config_at(self, event):
        return self.config.with_draft(self.root / f"event-{event:03d}" / "checkpoint")

    def evaluation(self, event, destination=None):
        destination = destination or self.root / f"evaluation-{event:03d}"
        return {
            "status": "completed", "reference_policy": "record", "valid_executions": 256,
            "checkpoint": str(self.config_at(event).models.draft),
            "records_path": str(destination / "records.json"), "reference_mismatches": event,
            "totals": {"mean_native_generation_seconds": 100.0 - event,
                       "mean_request_seconds": 110.0 - event, "verification_calls": 1024 - event,
                       "accepted_draft_tokens": 2048 + event, "output_tokens": 4096 + event,
                       "committed_progress": 3840 + event},
        }

    def audit(self, event, config, root):
        audit = {"result_path": str(config.models.draft.parent / "result.json"),
                 "cumulative_optimizer_steps": event * 128, "cumulative_presentations": event * 256}
        return root / "audits" / f"E{event:02d}.json", audit

    def observe(self, observer, event, *, evaluation=None):
        observer(event=event, config=self.config_at(event), requests=deepcopy(self.requests),
                 destination=self.root / f"evaluation-event-{event:03d}", generator="borrowed-engine",
                 references={"fixture": "canonical"}, evaluation=evaluation)

    def test_complete_schedule_reuses_endpoints_and_has_no_special_fourth_event(self):
        observer = runner.FullCurveObserver(self.root)

        def evaluate(config, requests, destination, **kwargs):
            event = int(config.models.draft.parent.name.split("-")[1])
            self.assertEqual(config.training.learning_rate, 1.5e-4)
            self.assertEqual(config.evaluation.repeats, 1)
            self.assertEqual(kwargs, {"references": {"fixture": "canonical"},
                                      "generator": "borrowed-engine", "reference_policy": "record"})
            return self.evaluation(event, destination)

        with patch.object(runner, "_training_audit", side_effect=self.audit) as audit, \
                patch.object(runner, "retire_features", side_effect=lambda path, root: Path(path).parent / "feature_retirement.json"), \
                patch.object(runner, "retire_recoveries") as retire, \
                patch("graduate.online.evaluation.evaluate_checkpoint", side_effect=evaluate) as evaluate_mock:
            for event in range(59):
                supplied = self.evaluation(event) if event in (0, 58) else None
                self.observe(observer, event, evaluation=supplied)
            # A duplicate observer callback must not audit or score old payloads.
            for event in (0, 1, 4, 58):
                self.observe(observer, event, evaluation=self.evaluation(event))
        self.assertEqual(evaluate_mock.call_count, 57)
        self.assertEqual([call.args[0] for call in audit.call_args_list], list(range(1, 59)))
        points = runner.read_json(self.root / "curve.json")["points"]
        self.assertEqual([point["event"] for point in points], list(range(59)))
        self.assertEqual(points[0]["optimizer_updates"], 0)
        for event in (1, 4, 58):
            self.assertEqual(points[event]["optimizer_updates"], event * 128)
            self.assertEqual(points[event]["cumulative_training_responses"], event * 128)
            self.assertEqual(points[event]["presentations"], event * 256)
            self.assertEqual(points[event]["speedup"], 100 / (100 - event))
            self.assertEqual(points[event]["accepted_draft_tokens_per_call"], (2048 + event) / (1024 - event))
        self.assertGreater(retire.call_count, 0)

    def test_missing_native_endpoint_or_incomplete_evaluation_fails(self):
        observer = runner.FullCurveObserver(self.root)
        with self.assertRaisesRegex(ValueError, "Endpoint evaluations"):
            self.observe(observer, 0)
        broken = self.evaluation(0)
        broken["status"] = "validation_failed"
        with self.assertRaisesRegex(ValueError, "evaluation status"):
            self.observe(observer, 0, evaluation=broken)
        self.assertFalse((self.root / "curve/E00.json").exists())

    def test_recipe_guard_has_no_legacy_learning_rate(self):
        config = self.config.model_copy(update={
            "objective": self.config.objective.model_copy(update={"continuation": "adapt"}),
            "predictor_training": SimpleNamespace(responses=64, anchors=64, seed=20261130),
        })
        runner.check_config(config, self.root)
        for name, value in (("learning_rate", 3e-4), ("passes_per_event", 4),
                            ("responses_per_event", 64), ("max_optimizer_steps_per_event", 1)):
            wrong = config.model_copy(update={"training": config.training.model_copy(update={name: value})})
            with self.subTest(name=name), self.assertRaises(ValueError):
                runner.check_config(wrong, self.root)

    def test_event_audit_checks_actual_recipe_and_cumulative_steps(self):
        config = self.config_at(4)
        write_json(config.models.draft.parent / "result.json", {
            "event": 4, "published_draft": str(config.models.draft),
        })
        audit = {"starting_optimizer_steps": 384, "starting_presentations": 768,
                 "cumulative_optimizer_steps": 512, "cumulative_presentations": 1024}
        with patch.object(runner, "audit_event", return_value=audit) as native_audit:
            runner._training_audit(4, config, self.root)
        self.assertEqual(native_audit.call_args.kwargs,
                         {"passes": 2, "learning_rate": 1.5e-4, "responses_per_event": 128})
        audit["cumulative_optimizer_steps"] += 1
        with patch.object(runner, "audit_event", return_value=audit), \
                self.assertRaisesRegex(ValueError, "cumulative Adam"):
            runner._training_audit(4, config, self.root)

    def test_run_uses_qualified_workflow_and_explicit_endpoint_reuse_on_resume(self):
        config = self.config.model_copy(update={
            "objective": self.config.objective.model_copy(update={"continuation": "adapt"}),
            "predictor_training": SimpleNamespace(responses=64, anchors=64, seed=20261130),
        })
        result = {"status": "online_completed", "completed_events": 58,
                  "cumulative_optimizer_steps": 7424, "cumulative_presentations": 14848}

        def complete(*args, **kwargs):
            write_json(self.root / "curve.json", {"points": [{"event": event} for event in range(59)]})
            return result

        with patch.object(runner, "load_config", return_value=config), \
                patch("graduate.online.workflow.run_online", side_effect=complete) as native:
            runner.run(self.root / "config.toml", self.root)
        self.assertEqual(native.call_args.args[0], config)
        self.assertEqual(set(native.call_args.kwargs),
                         {"event_observer", "reference_policy", "completed_evaluation_records", "phase_guard"})
        self.assertEqual(native.call_args.kwargs["phase_guard"].path, self.root / "resource_checks.jsonl")
        self.assertEqual(native.call_args.kwargs["reference_policy"], "record")
        self.assertIsNone(native.call_args.kwargs["completed_evaluation_records"])
        with patch.object(runner, "load_config", return_value=config), \
                self.assertRaisesRegex(ValueError, "do not silently restart"):
            runner.run(self.root / "config.toml", self.root)

        checkpoint = self.config_at(58).models.draft
        checkpoint.mkdir(parents=True)
        (checkpoint / "recovery.pt").write_text("mock complete recovery")
        evaluation_path = self.root / "evaluation-final/result.json"
        records_path = self.root / "evaluation-final/records.json"
        write_json(evaluation_path, {"records_path": str(records_path)})
        write_json(records_path, [{"raw_path": "/retained/a.json"}, {"raw_path": "/retained/b.json"}])
        write_json(self.root / "curve/E58.json", {"checkpoint": str(checkpoint),
                                                 "evaluation_path": str(evaluation_path)})
        with patch.object(runner, "load_config", return_value=config), \
                patch("graduate.online.workflow.run_online", side_effect=complete) as native:
            runner.run(self.root / "config.toml", self.root, resume=checkpoint)
        self.assertEqual(native.call_args.args[0].online.resume_from, checkpoint)
        self.assertEqual(native.call_args.kwargs["completed_evaluation_records"],
                         {"58": ["/retained/a.json", "/retained/b.json"]})
        self.assertIsNone(config.online.resume_from)

    def test_feature_retirement_restores_thread_setting_on_failure_and_skips_finished_receipt(self):
        event = self.root / "event-001/result.json"
        with patch("torch.get_num_threads", return_value=13), patch("torch.set_num_threads") as restore, \
                patch.object(runner, "retire_event_features", side_effect=RuntimeError("fixture failure")) as retire:
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                runner.retire_features(event, self.root)
        restore.assert_called_once_with(13)
        self.assertEqual(retire.call_args.kwargs, {"owned_root": self.root, "role": "trial", "allow_parent": True})
        write_json(event.parent / "feature_retirement.json", {
            "status": "retired", "event_result": str(event), "features": [{"path": str(event.parent / "features.pt")}],
        })
        with patch.object(runner, "retire_event_features") as retire:
            runner.retire_features(event, self.root)
        retire.assert_not_called()

    def test_rolling_recovery_retention_preserves_all_exports_and_latest_two(self):
        points = []
        for event in range(1, 5):
            checkpoint = self.config_at(event).models.draft
            checkpoint.mkdir(parents=True)
            for name in ("model.safetensors", "config.json", "recovery.pt"):
                (checkpoint / name).write_text(f"fixture-{event}-{name}")
            retirement = checkpoint.parent / "feature_retirement.json"
            write_json(retirement, {"status": "retired", "retained_evidence": [
                runner.inventory(checkpoint / name, digest=True)
                for name in ("model.safetensors", "config.json", "recovery.pt")
            ]})
            points.append({"event": event, "checkpoint": str(checkpoint),
                           "feature_retirement_path": str(retirement)})
        # Record only the would-be deletions. No payload is deleted by this test.
        original_unlink = Path.unlink
        retired = []

        def unlink(path, *args, **kwargs):
            if path.name == "recovery.pt":
                retired.append(path)
            else:
                original_unlink(path, *args, **kwargs)  # atomic JSON writer's temporary cleanup

        with patch.object(Path, "unlink", unlink):
            runner.retire_recoveries(points, self.root)
        self.assertEqual(retired, [Path(point["checkpoint"]) / "recovery.pt" for point in points[:2]])
        for point in points:
            self.assertTrue((Path(point["checkpoint"]) / "model.safetensors").is_file())
        for point in points[-2:]:
            self.assertTrue((Path(point["checkpoint"]) / "recovery.pt").is_file())
        ledger = runner.read_json(self.root / "retention/recovery-E01.json")
        self.assertEqual(ledger["status"], "retired")
        self.assertIn("deleted, not archived", ledger["lost_capability"])


if __name__ == "__main__":
    unittest.main()
