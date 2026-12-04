"""CPU continuation-plan and controller tests; native work is never launched."""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.ciod_recipe_search import continuation
from graduate.storage import write_json


def fixture(root):
    write_json(root / "ORIGINAL_CLOCK.json", {"started_epoch": 123.5})
    write_json(root / "CAMPAIGN.json", {"status": "running", "failed_jobs": ["A0", "A2", "A5"],
                                        "completed_jobs": ["parent", "canonical", "A1", "A3", "A4"]})
    parent_checkpoint = root / "parent/run/event-004/checkpoint"
    checkpoints = {"PARENT": (parent_checkpoint, 4)}
    checkpoints.update({trial: (root / "trials" / trial / f"old/event-{event:03d}/checkpoint", event)
                        for trial, event in (("A0", 7), ("A2", 9), ("A5", 8))})
    for checkpoint, event in checkpoints.values():
        checkpoint.mkdir(parents=True)
        for name in ("model.safetensors", "recovery.pt", "config.json"):
            (checkpoint / name).write_text("metadata-only test fixture")
        write_json(checkpoint.parent / "result.json", {"event": event, "status": "completed",
                                                      "published_draft": str(checkpoint)})
    parent_probe = root / "parent/probe/result.json"
    write_json(parent_probe, {"status": "completed", "totals": {"mean_native_generation_seconds": 1.0}})
    parent_receipt = root / "jobs/parent/receipt.json"
    write_json(parent_receipt, {"status": "completed", "trial": "PARENT", "result": {
        "completed_events": 4, "final_draft": str(parent_checkpoint), "final_evaluation_path": str(parent_probe)}})
    canonical_receipt = root / "jobs/canonical/receipt.json"
    canonical_refs = root / "jobs/canonical/evaluation/references.json"
    write_json(canonical_refs, {"fixture": "immutable"})
    # Actual worker shape: receipt.result is evaluate()'s return, whose own
    # result contains evaluate_checkpoint()'s canonical reference path.
    write_json(canonical_receipt, {"status": "completed", "result": {
        "evaluation": str(root / "jobs/canonical/evaluation/result.json"),
        "result": {"status": "completed", "references_path": str(canonical_refs)}}})
    checks = root / "qualification/PASSED.json"
    write_json(checks, {"parent": {"status": "passed"}, "observer": {"status": "passed"}})
    probes = root / "completed-probes-A0.json"
    write_json(probes, {"7": ["/retained/raw/0000-01.json"]})
    trials = {}
    for trial in sorted(continuation.TRIALS):
        if trial in checkpoints:
            checkpoint, event = checkpoints[trial]
            trials[trial] = {"mode": "resume", "checkpoint": str(checkpoint),
                             "completed_events": event, "job_name": f"resume-record-001-{trial}"}
            if trial == "A0":
                trials[trial]["completed_probes"] = str(probes)
        elif trial == "A6":
            trials[trial] = {"mode": "fork", "checkpoint": str(parent_checkpoint),
                             "completed_events": 4, "job_name": "resume-record-001-A6"}
        else:
            path = root / "jobs" / trial / "receipt.json"
            write_json(path, {"status": "completed", "trial": trial,
                              "result": {"completed_events": 12}})
            trials[trial] = {"mode": "reuse", "receipt": str(path)}
    return {"schema": continuation.SCHEMA, "root": str(root), "attempt_id": "record-001",
            "gpus": ["0", "1"], "reserve_bytes": 400_000_000_000, "peak_budget_bytes": 50_000_000_000,
            "original_clock_sha256": continuation.sha256(root / "ORIGINAL_CLOCK.json"),
            "required_stopped_pids": [9001], "required_stopped_process_groups": [9002],
            "parent_receipt": str(parent_receipt), "canonical_receipt": str(canonical_receipt),
            "parent_check": {"path": str(checks), "component": "parent"},
            "observer_check": {"path": str(checks), "component": "observer"},
            "probe_references": str(root / "sealed/PROBE_REFERENCES.json"), "trials": trials,
            "reference_observations": [{"scope": "probe", "evaluation": "/retained/failed-probe/result.json",
                                        "trial": "A0", "event": 7, "attempt": "original"}]}


class FakeCoordinator:
    def __init__(self, *args, **kwargs):
        pass

    @contextmanager
    def locked_state(self, **kwargs):
        yield {"active": {}, "waiting": []}


class FakeCampaign:
    instances = []
    fail_start = False

    def __init__(self, root, gpus, *args, **kwargs):
        self.root, self.gpus, self.active = Path(root), gpus, {}
        self.status = {"status": "running", "failed_jobs": []}
        self.started = 123.5
        self.starts, self.stopped = [], False
        self.__class__.instances.append(self)
        self.save()

    def save(self):
        write_json(self.root / "CAMPAIGN.json", self.status)

    def admission(self, **kwargs):
        return {"passed": True}

    def start(self, name, gpu, action, config, **options):
        if self.fail_start:
            raise RuntimeError("fixture launch failure")
        self.starts.append((name, gpu, action, config, options))
        path = self.root / "jobs" / name / "receipt.json"
        write_json(path, {"status": "completed", "trial": options["trial"], "result": {"completed_events": 12}})
        self.active[name] = (None, None, gpu, path, 0)
        return path

    def poll(self):
        self.active.clear()

    def retire_completed_pools(self):
        pass

    def stop_own_jobs(self):
        self.stopped = True

    def finalize(self, *args, **kwargs):
        self.final_args, self.final_options = args, kwargs
        self.status["status"] = "completed"
        path = kwargs["output_directory"] / "FINAL_MEASUREMENTS.json"
        write_json(path, {"status": "fixture"})
        return path


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan = fixture(self.root)
        FakeCampaign.instances, FakeCampaign.fail_start = [], False

    def test_mixed_plan_accepts_own_resume_completed_reuse_and_new_fork(self):
        parent, canonical, order = continuation.validate_plan(self.plan)
        self.assertEqual(parent["result"]["completed_events"], 4)
        self.assertIn("references_path", canonical["result"]["result"])
        self.assertEqual(set(order), continuation.TRIALS)

    def test_missing_trial_and_clock_change_are_rejected(self):
        changed = deepcopy(self.plan)
        del changed["trials"]["A6"]
        with self.assertRaises(ValueError):
            continuation.validate_plan(changed)
        write_json(self.root / "ORIGINAL_CLOCK.json", {"started_epoch": 999})
        with self.assertRaisesRegex(ValueError, "clock"):
            continuation.validate_plan(self.plan)

    def test_own_checkpoint_binding_and_complete_recovery_required(self):
        changed = deepcopy(self.plan)
        changed["trials"]["A0"].update(checkpoint=changed["trials"]["A2"]["checkpoint"], completed_events=9)
        with self.assertRaisesRegex(ValueError, "own committed"):
            continuation.validate_plan(changed)
        (Path(self.plan["trials"]["A0"]["checkpoint"]) / "recovery.pt").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            continuation.validate_plan(self.plan)

    def test_existing_attempt_and_restarting_old_trial_from_e4_are_rejected(self):
        path = self.root / "jobs" / self.plan["trials"]["A0"]["job_name"]
        path.mkdir()
        with self.assertRaisesRegex(ValueError, "unavailable"):
            continuation.validate_plan(self.plan)
        path.rmdir()
        write_json(self.root / "jobs/A6/receipt.json", {"status": "failed"})
        with self.assertRaisesRegex(ValueError, "existing work"):
            continuation.validate_plan(self.plan)

    def test_failed_endpoint_cannot_be_reused(self):
        path = Path(self.plan["trials"]["A1"]["receipt"])
        value = json.loads(path.read_text())
        value["status"] = "failed"
        write_json(path, value)
        with self.assertRaisesRegex(ValueError, "completed E12"):
            continuation.validate_plan(self.plan)

    def test_process_and_entire_group_must_be_gone(self):
        with patch.object(continuation.os, "kill", side_effect=ProcessLookupError), \
             patch.object(continuation.os, "killpg", side_effect=ProcessLookupError):
            continuation.require_stopped(self.plan)
        with patch.object(continuation.os, "kill", return_value=None), \
             patch.object(continuation.os, "killpg", side_effect=ProcessLookupError):
            with self.assertRaisesRegex(RuntimeError, "still exists"):
                continuation.require_stopped(self.plan)
        with patch.object(continuation.os, "kill", side_effect=ProcessLookupError), \
             patch.object(continuation.os, "killpg", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "still exists"):
                continuation.require_stopped(self.plan)

    def test_resume_options_never_fork_or_change_recipe(self):
        options = continuation.worker_options("A0", self.plan["trials"]["A0"], self.plan["probe_references"])
        self.assertEqual(options["events"], 12)
        self.assertEqual(options["reference_policy"], "record")
        self.assertIn("resume", options)
        self.assertNotIn("fork", options)
        self.assertEqual(options["completed_probes"], Path(self.plan["trials"]["A0"]["completed_probes"]))
        self.assertEqual(set(options), {"trial", "events", "observe", "references", "reference_policy", "resume", "completed_probes"})

    def run_controller(self):
        plan_path = self.root / "NEXT_PLAN.json"
        write_json(plan_path, self.plan)
        with patch.object(continuation, "Campaign", FakeCampaign), \
             patch.object(continuation, "PhaseCoordinator", FakeCoordinator), \
             patch.object(continuation, "require_stopped"), \
             patch.object(continuation.subprocess, "check_output", return_value=""), \
             patch.object(continuation.time, "sleep"), \
             patch.dict(continuation.os.environ, {"CIOD_EXECUTION_COMMIT": "fixture"}):
            return continuation.run(plan_path)

    def test_controller_preserves_clock_old_attempts_and_all_seven_bookkeeping(self):
        clock = (self.root / "ORIGINAL_CLOCK.json").read_bytes()
        previous = (self.root / "CAMPAIGN.json").read_bytes()
        old_job = Path(self.plan["trials"]["A1"]["receipt"])
        old_bytes = old_job.read_bytes()
        result_path = self.run_controller()
        result = json.loads(result_path.read_text())
        campaign = FakeCampaign.instances[0]
        self.assertEqual(result["status"], "completed")
        self.assertEqual((result_path.parent / "PREVIOUS_CAMPAIGN.json").read_bytes(), previous)
        self.assertEqual((self.root / "ORIGINAL_CLOCK.json").read_bytes(), clock)
        self.assertEqual(old_job.read_bytes(), old_bytes)
        self.assertEqual({row[4]["trial"] for row in campaign.starts}, {"A0", "A2", "A5", "A6"})
        self.assertEqual(set(campaign.final_options["trial_jobs"]), continuation.TRIALS)
        self.assertTrue(campaign.final_options["require_all_trials"])
        self.assertEqual(campaign.final_args[3], str(self.root / "jobs/canonical/evaluation/references.json"))
        self.assertEqual(campaign.final_options["reference_observations"], self.plan["reference_observations"])
        self.assertTrue(result["original_clock_unchanged"])

    def test_failed_new_attempt_preserves_failure_receipt(self):
        FakeCampaign.fail_start = True
        with self.assertRaisesRegex(RuntimeError, "fixture launch failure"):
            self.run_controller()
        result = json.loads((self.root / "continuations/record-001/CONTINUATION.json").read_text())
        self.assertEqual(result["status"], "failed")
        self.assertIn("fixture launch failure", result["error"])
        self.assertTrue(result["original_clock_unchanged"])
        self.assertTrue(FakeCampaign.instances[0].stopped)

    def test_alive_controller_cannot_overwrite_campaign(self):
        plan_path = self.root / "NEXT_PLAN.json"
        write_json(plan_path, self.plan)
        old = (self.root / "CAMPAIGN.json").read_bytes()
        with patch.object(continuation, "Campaign") as constructor, \
             patch.object(continuation, "require_stopped", side_effect=RuntimeError("still alive")):
            with self.assertRaisesRegex(RuntimeError, "still alive"):
                continuation.run(plan_path)
        constructor.assert_not_called()
        self.assertEqual((self.root / "CAMPAIGN.json").read_bytes(), old)

    def test_finalization_refuses_missing_authoritative_trials(self):
        campaign = continuation.Campaign.__new__(continuation.Campaign)
        campaign.root = self.root
        with self.assertRaisesRegex(ValueError, "every recipe"):
            campaign.finalize({}, {}, {}, "references.json", trial_jobs={"A0": "unused"},
                              require_all_trials=True)

    def test_finalization_cannot_silently_select_without_every_e12_probe(self):
        campaign = continuation.Campaign.__new__(continuation.Campaign)
        campaign.root = self.root
        jobs = {}
        for trial in sorted(continuation.TRIALS):
            path = self.root / "jobs" / f"new-{trial}" / "receipt.json"
            write_json(path, {"status": "completed", "result": {"output_directory": str(self.root / trial)}})
            jobs[trial] = path
        with patch("experiments.ciod_recipe_search.accounting.audit_run", return_value={}), \
             patch("experiments.ciod_recipe_search.accounting.compare_feedback_ids", return_value=[]):
            with self.assertRaisesRegex(ValueError, "E5–E12 probe"):
                campaign.finalize({"trial": "PARENT", "event": 4}, {}, {}, "references.json",
                                  trial_jobs=jobs, require_all_trials=True)


if __name__ == "__main__":
    unittest.main()
