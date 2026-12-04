"""Additional exact checks for full feedback collection and quiet evaluation."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from experiments.ciod_recipe_search.full_colocation_checks import (
    audit_phase_log, compare_feedback, compare_final_probe, compare_full_events, configuration_contract,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return str(path)


def report():
    return {"failures": [], "counts": {"tensors": 0, "scalars": 0, "scalar_mismatches": 0}}


def feedback_fixture(root, name):
    event = root / name / "event-005"
    checkpoint = event / "checkpoint"
    checkpoint.mkdir(parents=True)
    directory = event / "collection/0000"
    record_id = f"{name}:source1"
    outcome = {"request_id": "source1", "training_eligible": True, "output_tokens": 2,
               "verification_calls": 1, "accepted_draft_tokens": 1,
               "collection_seconds": 10 if name == "left" else 20,
               "feedback_preparation_seconds": 1 if name == "left" else 2,
               "generation_path": write(directory / "generation.json", {
                   "request_id": "source1", "purpose": "feedback", "prompt_ids": [1, 2],
                   "response_ids": [3, 4], "finish_reason": "eos", "prefill_forwards": 1,
                   "trace": [{"draft_tokens": [4], "target_argmax": [4], "committed_progress": 1}],
                   "runtime": {"backend": "fixture"}, "collection_seconds": len(name),
                   "native_generation_seconds": len(name) / 2}),
               "preparation_path": write(directory / "preparation.json", {
                   "terminal_forward_count": 1, "retained_terminal_rows": 1,
                   "teacher_preparation_seconds": len(name), "peak_cuda_bytes": len(name)})}
    write(directory / "response.json", {"record_id": record_id, "session_id": name,
                                         "request_index": 0, "checkpoint_id": "/same-parent",
                                         "metadata": {"request_id": "source1"},
                                         "prompt_ids": [1, 2], "response_ids": [3, 4]})
    write(event / "native/000000.json", {"response_ids": [3, 4], "trace": [], "raw_blocks": [],
                                          "target_graph_forward_flags": [False, True],
                                          "peak_cuda_bytes": len(name)})
    torch.save({"record_id": record_id, "input_ids": torch.tensor([[1, 2, 3, 4]]),
                "hidden_states": torch.ones(1, 4, 2, dtype=torch.bfloat16),
                "label_binding": {"record_id": record_id, "native_capture_validated": True}},
               directory / "features.pt")
    collection = {"outcomes_path": write(event / "collection/outcomes.json", [outcome])}
    job = {"final_draft": str(checkpoint)}
    detail = ({}, collection, {record_id: "source1"}, [], [])
    return job, detail


def evaluation_fixture(root, name):
    directory = root / name / "evaluation-final"
    checkpoint = f"/{name}/checkpoint"
    records, references = [], {}
    for ordinal in range(64):
        record_id = f"q{ordinal}"
        raw = {"record_id": record_id, "request_ordinal": ordinal, "repeat": 1,
               "checkpoint": checkpoint, "prompt_ids": [1], "response_ids": [2, 3],
               "trace": [{"draft_tokens": [3], "accepted_draft_tokens": 1}],
               "finish_reason": "eos", "output_tokens": 2, "verification_calls": 1,
               "accepted_draft_tokens": 1, "committed_progress": 1,
               "request_seconds": len(name), "native_generation_seconds": len(name) / 2}
        records.append({key: value for key, value in raw.items()
                        if key not in ("checkpoint", "prompt_ids", "response_ids", "trace")})
        records[-1].update(valid=True, validation_errors=[],
                           raw_path=write(directory / "raw" / f"{ordinal:04d}-01.json", raw))
        references[record_id] = {"record_id": record_id, "prompt_ids": [1], "response_ids": [2, 3],
                                 "finish_reason": "eos", "source_checkpoint": "/shared/E4"}
    result = {"status": "completed", "metrics_valid": True, "planned_executions": 64,
              "valid_executions": 64, "invalid_executions": 0, "failed_executions": 0,
              "unattempted_executions": 0, "checkpoint": checkpoint,
              "records_path": write(directory / "records.json", records),
              "references_path": write(directory / "references.json", references),
              "runtime": {"backend": "fixture"}}
    return {"final_draft": checkpoint, "final_evaluation_path": write(directory / "result.json", result)}


class FullEventChecksTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ciod-full-checks-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_feedback_remaps_only_authenticated_session_identity_and_times(self):
        left, left_detail = feedback_fixture(self.root, "left")
        right, right_detail = feedback_fixture(self.root, "right")
        output = report()
        with patch("experiments.ciod_recipe_search.full_colocation_checks.event_records",
                   side_effect=[left_detail, right_detail]):
            compare_feedback(left, right, output)
        self.assertEqual(output["failures"], [])
        self.assertEqual(output["feedback_packets_compared"], 1)
        self.assertEqual(output["counts"]["tensors"], 2)

    def test_changed_features_fail_even_when_tokens_and_trace_match(self):
        left, left_detail = feedback_fixture(self.root, "left")
        right, right_detail = feedback_fixture(self.root, "right")
        path = self.root / "right/event-005/collection/0000/features.pt"
        packet = torch.load(path, weights_only=True)
        packet["hidden_states"][0, 1, 0] = 2
        torch.save(packet, path)
        output = report()
        with patch("experiments.ciod_recipe_search.full_colocation_checks.event_records",
                   side_effect=[left_detail, right_detail]):
            compare_feedback(left, right, output)
        self.assertTrue(any(row["path"].endswith("features.hidden_states") for row in output["failures"]))

    def test_native_graph_policy_changes_are_not_hidden_as_timing(self):
        left, left_detail = feedback_fixture(self.root, "left")
        right, right_detail = feedback_fixture(self.root, "right")
        path = self.root / "right/event-005/native/000000.json"
        native = json.loads(path.read_text())
        native["target_graph_forward_flags"] = [False, False]
        write(path, native)
        output = report()
        with patch("experiments.ciod_recipe_search.full_colocation_checks.event_records",
                   side_effect=[left_detail, right_detail]):
            compare_feedback(left, right, output)
        self.assertTrue(any("target_graph_forward_flags" in row["path"] for row in output["failures"]))

    def test_final_probe_uses_64_exact_raw_outputs_despite_different_paths_and_times(self):
        output = report()
        compare_final_probe(evaluation_fixture(self.root, "left"), evaluation_fixture(self.root, "right"), output)
        self.assertEqual(output["failures"], [])
        self.assertEqual(output["evaluation_requests_compared"], 64)

    def test_final_trace_difference_fails_even_when_tokens_and_counts_match(self):
        left, right = evaluation_fixture(self.root, "left"), evaluation_fixture(self.root, "right")
        path = self.root / "right/evaluation-final/raw/0000-01.json"
        raw = json.loads(path.read_text())
        raw["trace"][0]["draft_tokens"] = [5]
        write(path, raw)
        output = report()
        compare_final_probe(left, right, output)
        self.assertTrue(any("raw.trace" in row["path"] for row in output["failures"]))

    def test_final_probe_rejects_stale_checkpoint_or_omitted_request(self):
        left, right = evaluation_fixture(self.root, "left"), evaluation_fixture(self.root, "right")
        path = self.root / "right/evaluation-final/records.json"
        records = json.loads(path.read_text())
        write(path, records[:-1])
        path = self.root / "right/evaluation-final/raw/0000-01.json"
        raw = json.loads(path.read_text())
        raw["checkpoint"] = "/wrong-checkpoint"
        write(path, raw)
        output = report()
        compare_final_probe(left, right, output)
        self.assertTrue(any("record_count" in row["path"] for row in output["failures"]))
        self.assertTrue(any("checkpoint" in row["path"] for row in output["failures"]))

    def test_identically_invalid_probe_outputs_cannot_pass_by_matching_each_other(self):
        jobs = [evaluation_fixture(self.root, name) for name in ("left", "right")]
        for name in ("left", "right"):
            path = self.root / name / "evaluation-final/raw/0000-01.json"
            raw = json.loads(path.read_text())
            raw["response_ids"] = [9, 3]
            write(path, raw)
            path = self.root / name / "evaluation-final/records.json"
            rows = json.loads(path.read_text())
            rows[0].update(valid=False, validation_errors=["Output differs"])
            write(path, rows)
        output = report()
        compare_final_probe(*jobs, output)
        self.assertTrue(any("canonical" in row["path"] for row in output["failures"]))
        self.assertTrue(any("validity" in row["path"] for row in output["failures"]))

    def test_only_operational_config_locators_are_excluded(self):
        left = {"online": {"events": 5, "output_dir": "/a", "resume_from": "/parent"},
                "training": {"learning_rate": 3e-4}}
        right = deepcopy(left)
        right["online"]["output_dir"] = "/b"
        self.assertEqual(configuration_contract(left), configuration_contract(right))
        right["training"]["learning_rate"] = 6e-4
        self.assertNotEqual(configuration_contract(left), configuration_contract(right))

    def test_wrapper_preserves_failure_receipt(self):
        output = self.root / "comparison.json"
        with patch("experiments.ciod_recipe_search.full_colocation_checks.completed_job",
                   side_effect=ValueError("unfinished fixture")):
            result = compare_full_events(self.root / "a.json", self.root / "b.json", output)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"]["message"], "unfinished fixture")
        self.assertEqual(json.loads(output.read_text()), result)


class PhaseAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ciod-phase-audit-")
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "phase_events.jsonl"

    def audit(self, rows, capacity=2):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return audit_phase_log(self.path, capacity)

    @staticmethod
    def lease(token, phase, sequence, gpu="GPU0"):
        return {"token": token, "worker_id": token, "phase": phase, "sequence": sequence,
                "gpu": gpu, "pid": sequence, "process_group": sequence, "requested_epoch": sequence}

    @staticmethod
    def event(lease, action, **fields):
        return {**lease, "action": action, **fields}

    def test_downgrade_then_shared_work_then_quiet_probe(self):
        engine = self.lease("a", "serving", 1)
        training = self.lease("b", "training", 2)
        shared = {**engine, "phase": "training"}
        probe = self.lease("a-final", "serving", 3)
        rows = [self.event(engine, "requested"), self.event(engine, "granted"),
                self.event(training, "requested"),
                self.event(shared, "downgraded_to_shared", previous_phase="serving"),
                self.event(training, "granted"), self.event(probe, "requested"),
                self.event(shared, "released"), self.event(training, "released"),
                self.event(probe, "granted"), self.event(probe, "released")]
        result = self.audit(rows)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["maximum_active_by_gpu"], {"GPU0": 2})
        self.assertEqual(self.audit(rows, capacity=1)["status"], "failed")

    def test_serving_is_exclusive_across_physical_cards(self):
        serving = self.lease("a", "serving", 1)
        training = self.lease("b", "training", 2, gpu="GPU1")
        rows = [self.event(serving, "requested"), self.event(serving, "granted"),
                self.event(training, "requested"), self.event(training, "granted"),
                self.event(training, "released"), self.event(serving, "released")]
        self.assertEqual(self.audit(rows)["status"], "failed")

    def test_unmatched_release_open_lease_and_failed_cleanup_are_failures(self):
        lease = self.lease("a", "training", 1)
        for rows in ([self.event(lease, "released")],
                     [self.event(lease, "requested"), self.event(lease, "granted")],
                     [self.event(lease, "requested"), self.event(lease, "granted"),
                      self.event(lease, "failed_blocked"), self.event(lease, "stopped_worker_released")]):
            with self.subTest(rows=rows):
                self.assertEqual(self.audit(rows)["status"], "failed")

    def test_identity_changes_or_jump_over_waiting_serving_fail(self):
        first = self.lease("a", "training", 1)
        exclusive = self.lease("b", "serving", 2)
        last = self.lease("c", "training", 3)
        rows = [self.event(first, "requested"), self.event(first, "granted"),
                self.event(exclusive, "requested"), self.event(last, "requested"),
                self.event(last, "granted"), self.event(first, "released"),
                self.event(last, "released"), self.event(exclusive, "granted"),
                self.event(exclusive, "released")]
        self.assertEqual(self.audit(rows)["status"], "failed")
        rows = [self.event(first, "requested"), self.event(first, "granted", gpu="GPU1"),
                self.event(first, "released", gpu="GPU1")]
        self.assertEqual(self.audit(rows)["status"], "failed")

    def test_empty_and_corrupted_logs_fail(self):
        self.assertEqual(self.audit([])["status"], "failed")
        self.path.write_text("{incomplete\n")
        self.assertEqual(audit_phase_log(self.path, 2)["status"], "failed")


if __name__ == "__main__":
    unittest.main()
