"""Event accounting and narrow, ledger-first teacher-feature retirement."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.ciod_recipe_search.accounting import (
    audit_event, audit_run, compare_feedback_ids, retire_event_features,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return str(path)


def fixture(root, *, event=5, passes=2, starting_steps=512, starting_presentations=1024):
    directory = root / f"event-{event:03d}"
    collection = directory / "collection"
    outcomes, manifest, records = [], [], []
    for index in range(2):
        request_id = f"q{event}-{index}"
        packet_dir = collection / str(index)
        response = {"record_id": f"session:{request_id}", "metadata": {"request_id": request_id},
                    "prompt_ids": [1, 2], "response_ids": [3, 4], "finish_reason": "eos"}
        response_path = write(packet_dir / "response.json", response)
        generation_path = write(packet_dir / "generation.json", {
            **{key: response[key] for key in ("prompt_ids", "response_ids", "finish_reason")},
            "request_id": request_id})
        preparation_path = write(packet_dir / "preparation.json", {"teacher_preparation_seconds": 0.1})
        (packet_dir / "features.pt").write_bytes(b"fixture only; retirement test replaces with tensors")
        manifest.append({"response": response_path, "features": str(packet_dir / "features.pt")})
        outcomes.append({"request_id": request_id, "training_eligible": True, "output_tokens": 2,
                         "generation_path": generation_path, "preparation_path": preparation_path,
                         "feedback_preparation_seconds": 0.2, "collection_seconds": 1.0})
        records.append(response["record_id"])
    write(collection / "inputs.json", {"requests": [{"record_id": row["request_id"]} for row in outcomes]})
    collection_path = write(collection / "result.json", {
        "status": "collection_completed", "optimizer_steps": 0,
        "feedback_manifest": write(collection / "manifest.json", manifest),
        "outcomes_path": write(collection / "outcomes.json", outcomes),
        "consumed_requests": 2, "training_responses": 2})
    rows = []
    for pass_index in range(1, passes + 1):
        for record_id in records:
            ordinal = len(rows) + 1
            row = {"pass": pass_index, "record_id": record_id, "presentation": ordinal,
                   "cumulative_presentation": starting_presentations + ordinal,
                   "cumulative_optimizer_step": starting_steps + ordinal // 2, "loss": 0.5,
                   "anchors": [2]}
            if ordinal % 2 == 0:
                row.update(optimizer_step=ordinal // 2, gradient_norm=1.0)
            rows.append(row)
    (directory / "presentations.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    bindings = [{"record_id": record_id, "anchors": [2]} for record_id in records]
    write(directory / "predictor/bindings.json", bindings)
    for phase in ("before", "after"):
        write(directory / f"predictor/{phase}.json", {"status": "completed", "responses": bindings})
    history_path = write(directory / "predictor/history.json", {"retention": "cumulative", "version": f"P{event}"})
    predictor_path = write(directory / "predictor/result.json", {
        "history_path": history_path, "next_predictor_version": f"P{event}",
        "before_seconds": 0.3, "after_seconds": 0.4,
        "fit": {"wall_seconds": 0.5, "completed_transition": f"D{event}"}})
    checkpoint = directory / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"placeholder; CPU retirement test replaces")
    (checkpoint / "recovery.pt").write_bytes(b"placeholder; CPU retirement test replaces")
    write(checkpoint / "config.json", {"model_type": "fixture"})
    recipe = {"passes_per_event": passes, "learning_rate": 0.0003,
              "effective_learning_rates": [0.0003], "starting_optimizer_steps": starting_steps,
              "starting_presentations": starting_presentations}
    write(directory / "training_recipe.json", recipe)
    return Path(write(directory / "result.json", {
        "event": event, "status": "completed", "recipe": recipe,
        "training": {"responses": 2, "presentations": 2 * passes, "available_presentations": 2 * passes,
                     "optimizer_steps": passes, "max_optimizer_steps_per_event": None,
                     "cumulative_optimizer_step": starting_steps + passes,
                     "cumulative_presentation": starting_presentations + 2 * passes, "training_seconds": 3.0},
        "cumulative_optimizer_steps": starting_steps + passes,
        "cumulative_presentations": starting_presentations + 2 * passes,
        "collection_path": collection_path, "predictor_training_path": predictor_path,
        "serving_path": write(directory / "serving.json", {"status": "closed", "loading_seconds": 2.0,
                                                            "shutdown_seconds": 0.1}),
        "training_startup_path": None, "published_draft": str(checkpoint),
        "training_activation_seconds": 0.2, "publication_and_offload_seconds": 0.4,
        "peak_training_cuda_bytes": 1000,
    }))


def audit(path, passes=2):
    return audit_event(path, passes=passes, learning_rate=0.0003, responses_per_event=2)


class AccountingTests(unittest.TestCase):
    def test_audits_all_presentations_and_separates_nested_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture(Path(directory), passes=4)
            result = audit(path, passes=4)
            self.assertEqual(result["optimizer_steps"], 4)
            self.assertEqual(result["presentations"], 8)
            self.assertEqual(result["eligible_ids"], ["q5-0", "q5-1"])
            self.assertEqual(result["costs"]["feedback_preparation_seconds"], 0.4)
            self.assertEqual(result["costs"]["teacher_preparation_seconds_nested"], 0.2)

    def test_duplicate_response_within_pass_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture(Path(directory))
            log = path.parent / "presentations.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            rows[1]["record_id"] = rows[0]["record_id"]
            log.write_text("\n".join(json.dumps(row) for row in rows))
            with self.assertRaisesRegex(ValueError, "once per pass"):
                audit(path)

    def test_recipe_and_nonfinite_loss_are_not_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "configured learning rate"):
                audit_event(path, passes=2, learning_rate=0.0006, responses_per_event=2)
            log = path.parent / "presentations.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            rows[0]["loss"] = float("nan")
            log.write_text("\n".join(json.dumps(row) for row in rows))
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                audit(path)

    def test_run_includes_prior_process_event_and_checks_continuity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = fixture(root / "previous")
            second = fixture(root / "resumed", event=6, starting_steps=514, starting_presentations=1028)
            run = Path(write(root / "result.json", {
                "status": "online_completed", "events": [{"event": 5, "result_path": str(first)},
                                                           {"event": 6, "result_path": str(second)}],
                "cumulative_optimizer_steps": 516, "cumulative_presentations": 1032,
                "elapsed_seconds": 10.0}))
            result = audit_run(run, trial="A0", passes=2, learning_rate=0.0003,
                               start_event=4, stop_event=6, responses_per_event=2)
            self.assertEqual(result["new_optimizer_steps"], 4)
            self.assertEqual(result["new_presentations"], 8)
            event = json.loads(second.read_text())
            event["status"] = "publication_pending"
            write(second, event)
            with self.assertRaisesRegex(ValueError, "event status"):
                audit_run(run, trial="A0", passes=2, learning_rate=0.0003,
                          start_event=4, stop_event=6, responses_per_event=2)

    def test_cross_arm_eligibility_is_reported_without_remapping(self):
        left = {"trial": "A0", "events": [{"event": 5, "eligible_ids": ["a", "b"]}]}
        right = {"trial": "A1", "events": [{"event": 5, "eligible_ids": ["a", "c"]}]}
        comparison = compare_feedback_ids([left, right])[0]
        self.assertFalse(comparison["same_ordered_eligible_ids"])
        self.assertEqual(comparison["trial_ids"], ["a", "c"])

    def test_parent_and_qualification_retirement_require_explicit_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = fixture(root, event=4)
            with self.assertRaisesRegex(ValueError, "Parent"):
                retire_event_features(parent, owned_root=root, role="trial")
            event = fixture(root, event=5)
            with self.assertRaisesRegex(ValueError, "Qualification"):
                retire_event_features(event, owned_root=root, role="qualification")

    def test_retirement_is_cpu_only_and_keeps_exact_evidence(self):
        # Run this on the A800's CPU. Importing helpers above does not import Torch.
        import torch
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = fixture(root)
            checkpoint = path.parent / "checkpoint"
            save_file({"weight": torch.ones(2)}, str(checkpoint / "model.safetensors"))
            torch.save({"boundary": "completed_event", "accumulation": 0,
                        "progress": {"optimizer_steps": 514, "presentations": 1028},
                        "predictor_history": json.loads((path.parent / "predictor/history.json").read_text())},
                       checkpoint / "recovery.pt")
            for feature_path in path.parent.glob("collection/*/features.pt"):
                response = json.loads((feature_path.parent / "response.json").read_text())
                torch.save({"record_id": response["record_id"], "prompt_length": 2,
                            "input_ids": torch.tensor([[1, 2, 3, 4]]),
                            "hidden_states": torch.ones(1, 4, 2, dtype=torch.bfloat16),
                            "target_last_hidden_states": torch.ones(1, 4, 2, dtype=torch.bfloat16),
                            "label_binding": {"native_capture_validated": True}}, feature_path)
            with patch.object(torch.cuda, "init", side_effect=AssertionError("CPU retirement initialized CUDA")):
                result = retire_event_features(path, owned_root=root, role="trial")
            self.assertEqual(result["status"], "retired")
            self.assertGreater(result["bytes_retired"], 0)
            self.assertEqual(len(result["features"]), 2)
            for row in result["features"]:
                self.assertEqual(len(row["sha256"]), 64)
                self.assertEqual(row["tensors"]["hidden_states"]["shape"], [1, 4, 2])
                self.assertFalse(Path(row["path"]).exists())
            self.assertTrue((checkpoint / "recovery.pt").exists())
            self.assertEqual(audit(path)["optimizer_steps"], 2)
            repeated = retire_event_features(path, owned_root=root, role="trial")
            self.assertEqual(repeated["bytes_retired"], result["bytes_retired"])


if __name__ == "__main__":
    unittest.main()
