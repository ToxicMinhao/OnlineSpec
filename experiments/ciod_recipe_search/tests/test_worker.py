"""Worker/checker orchestration with native execution and state loading mocked."""

from copy import copy, deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.ciod_recipe_search import checks, worker
from experiments.ciod_recipe_search.recipes import RECIPES
from experiments.ciod_recipe_search.supervisor import (
    candidate_metadata, measurement_order, select_candidates,
)
from graduate.config.settings import FEATURE_NAMES
from graduate.feedback.requests import GenerationRequest
from graduate.storage import write_json


class Settings(SimpleNamespace):
    def model_copy(self, *, update):
        result = copy(self)
        result.__dict__.update(update)
        return result

    def with_draft(self, draft):
        return self.model_copy(update={"models": self.models.model_copy(update={"draft": draft})})

    def model_dump(self, **kwargs):
        return {"models": {"draft": str(self.models.draft)},
                "evaluation": {"requests": str(self.evaluation.requests),
                               "repeats": self.evaluation.repeats}}


class FakeGenerator:
    runtime = {"fixture": True}
    peak_cuda_bytes = 0

    def __init__(self):
        self.captures = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def generate(self, prompt, *, capture):
        self.captures.append(capture)
        return SimpleNamespace(
            response_ids=[20, 2], finish_reason="eos", native_generation_seconds=0.05,
            trace=[{"accepted_draft_tokens": 1, "committed_progress": 2}],
        )


class WeightFile:
    """Only tests key handling; exact tensor comparisons have separate coverage."""
    def __init__(self, values):
        self.values = values

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def keys(self):
        return list(self.values)

    def get_tensor(self, name):
        return self.values[name]


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ciod-worker-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = Settings(
            models=Settings(draft=self.root / "released"),
            online=Settings(events=12, resume_from=None, output_dir=self.root / "runs"),
            evaluation=Settings(requests=self.root / "probe.json", repeats=1),
            training=Settings(passes_per_event=2, learning_rate=3e-4),
        )
        self.request = GenerationRequest(record_id="dev", prompt="development", role="evaluation")
        self.prepared = [(self.request, [10])]
        self.references = {"dev": {"record_id": "dev", "prompt_ids": [10],
                                   "response_ids": [20, 2], "finish_reason": "eos",
                                   "source_checkpoint": "E4"}}
        self.reference_path = self.root / "references.json"
        write_json(self.reference_path, self.references)

    def arguments(self, **updates):
        values = dict(config=self.root / "trial.toml", root=self.root, trial="A0",
                      events=None, resume=None, output_directory=None, references=None,
                      observe=False, observe_parent=False, fork=None,
                      checkpoint=self.root / "E4", panel=self.root / "dev.json",
                      receipt=self.root / "job/receipt.json", warmups=0)
        values.update(updates)
        return SimpleNamespace(**values)

    def test_train_forwards_explicit_parent_and_references_without_rewriting_initializer(self):
        parent, output = self.root / "E4", self.root / "qualification"
        args = self.arguments(events=5, fork=parent, output_directory=output,
                              references=self.reference_path, observe=True, observe_parent=True)
        with patch.object(worker, "load_config", return_value=self.config), \
                patch("graduate.online.workflow.run_online", return_value={"status": "online_completed"}) as run:
            worker.train(args)
        config = run.call_args.args[0]
        self.assertEqual(config.online.events, 5)
        self.assertEqual(config.online.output_dir, output)
        self.assertIsNone(config.online.resume_from)
        self.assertEqual(config.models.draft, self.config.models.draft)
        self.assertEqual(run.call_args.kwargs["recipe_fork"], parent)
        self.assertEqual(run.call_args.kwargs["initial_references"], self.references)
        self.assertTrue(run.call_args.kwargs["event_observer"].include_parent)
        self.assertEqual(run.call_args.kwargs["reference_policy"], "exact")
        self.assertEqual(self.config.online.events, 12)

    def test_ordinary_resume_stays_separate_and_incomplete_training_fails(self):
        resume = self.root / "E5"
        with patch.object(worker, "load_config", return_value=self.config), \
                patch("graduate.online.workflow.run_online", return_value={"status": "incomplete_feedback"}) as run:
            with self.assertRaisesRegex(RuntimeError, "declared endpoint"):
                worker.train(self.arguments(resume=resume))
        self.assertEqual(run.call_args.args[0].online.resume_from, resume)
        self.assertIsNone(run.call_args.kwargs["recipe_fork"])
        self.assertIsNone(run.call_args.kwargs["event_observer"])

    def test_record_policy_reaches_training_and_observer_without_changing_configuration(self):
        completed_path = self.root / "completed-probes.json"
        completed = {"7": [str(self.root / "retained/raw/0000-01.json")]}
        write_json(completed_path, completed)
        with patch.object(worker, "load_config", return_value=self.config), \
                patch("graduate.online.workflow.run_online", return_value={"status": "online_completed"}) as run:
            worker.train(self.arguments(reference_policy="record", observe=True, completed_probes=completed_path))
        self.assertEqual(run.call_args.kwargs["reference_policy"], "record")
        self.assertEqual(run.call_args.kwargs["completed_evaluation_records"], completed)
        observer = run.call_args.kwargs["event_observer"]
        self.assertEqual(observer.reference_policy, "record")
        self.assertFalse(hasattr(run.call_args.args[0], "reference_policy"))
        report = {"status": "completed", "records_path": str(self.root / "probe/records.json"),
                  "reference_policy": "record"}
        with patch("graduate.online.evaluation.evaluate_checkpoint", return_value=report) as evaluate:
            self.observe(observer, 7)
        self.assertEqual(evaluate.call_args.kwargs["reference_policy"], "record")
        self.assertEqual(evaluate.call_args.kwargs["completed_records"], completed["7"])
        self.assertEqual(worker.read_json(self.root / "probes/A0/E07.json")["reference_policy"], "record")

    def completed_event_fixture(self, checkpoint, event, *, passes=None, learning_rate=None):
        checkpoint.mkdir(parents=True, exist_ok=True)
        passes = self.config.training.passes_per_event if passes is None else passes
        learning_rate = self.config.training.learning_rate if learning_rate is None else learning_rate
        collection = checkpoint.parent / f"event-{event}-collection"
        write_json(collection / "outcomes.json", [
            {"request_id": f"feedback-{index}", "training_eligible": True} for index in range(128)
        ])
        write_json(collection / "result.json", {"outcomes_path": str(collection / "outcomes.json")})
        report = {"status": "completed", "event": event, "published_draft": str(checkpoint),
                  "collection_path": str(collection / "result.json"),
                  "training": {"responses": 128, "presentations": 128 * passes,
                               "optimizer_steps": 64 * passes, "max_optimizer_steps_per_event": None},
                  "recipe": {"passes_per_event": passes, "learning_rate": learning_rate,
                             "effective_learning_rates": [learning_rate]}}
        write_json(checkpoint.parent / "result.json", report)
        return report

    def observe(self, observer, event, *, evaluation=None):
        self.completed_event_fixture(self.config.models.draft, event)
        return observer(event=event, config=self.config, requests=self.prepared,
                        destination=self.root / f"probe-{event}", generator="borrowed",
                        references=self.references, evaluation=evaluation)

    def test_qualification_parent_observer_really_evaluates_before_training(self):
        report = {"status": "completed", "records_path": str(self.root / "probe-4/records.json")}
        with patch("graduate.online.evaluation.evaluate_checkpoint", return_value=report) as evaluate:
            self.observe(worker.DevelopmentObserver(self.root, "regular"), 4)
            evaluate.assert_not_called()
            self.observe(worker.DevelopmentObserver(self.root, "on", include_parent=True), 4)
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.kwargs["generator"], "borrowed")
        self.assertEqual(evaluate.call_args.kwargs["references"], self.references)
        self.assertTrue((self.root / "probes/on/E04.json").is_file())

    def test_final_report_is_reused_and_checkpoint_identity_cannot_be_reassigned(self):
        report = {"status": "completed", "records_path": str(self.root / "final/records.json")}
        observer = worker.DevelopmentObserver(self.root, "A0")
        with patch("graduate.online.evaluation.evaluate_checkpoint") as evaluate:
            self.observe(observer, 12, evaluation=report)
            self.observe(observer, 12, evaluation=report)
            evaluate.assert_not_called()
            original = self.config
            self.config = self.config.with_draft(self.root / "other")
            with self.assertRaisesRegex(ValueError, "different checkpoint"):
                self.observe(observer, 12, evaluation=report)
            self.config = original
        receipt = worker.read_json(self.root / "probes/A0/E12.json")
        self.assertEqual(receipt["evaluation"], str(self.root / "final/result.json"))

    def test_failed_probe_does_not_get_a_success_receipt(self):
        report = {"status": "validation_failed", "records_path": str(self.root / "bad/records.json")}
        with self.assertRaisesRegex(ValueError, "incomplete development probe"):
            self.observe(worker.DevelopmentObserver(self.root, "A1"), 5, evaluation=report)
        self.assertFalse((self.root / "probes/A1/E05.json").exists())

    def test_completed_event_gate_checks_parent_recipe_and_changed_pass_counts(self):
        config = self.config.model_copy(update={"training": Settings(passes_per_event=4, learning_rate=1.5e-4)})
        self.completed_event_fixture(config.models.draft, 4, passes=2, learning_rate=3e-4)
        self.assertEqual(worker.check_completed_event(4, config)["optimizer_steps"], 128)
        for passes in (1, 2, 4):
            config = config.model_copy(update={"training": Settings(passes_per_event=passes, learning_rate=1.5e-4)})
            report = self.completed_event_fixture(config.models.draft, 5, passes=passes, learning_rate=1.5e-4)
            self.assertEqual(worker.check_completed_event(5, config)["optimizer_steps"], 64 * passes)
            report["recipe"]["effective_learning_rates"] = [3e-4]
            write_json(config.models.draft.parent / "result.json", report)
            with self.assertRaisesRegex(ValueError, "accounting check failed"):
                worker.check_completed_event(5, config)

    def test_standalone_evaluation_keeps_native_control_outside_fresh_result_directory(self):
        generator = FakeGenerator()
        control_paths = []

        def load(config, control):
            # Real load_generator creates its control directory before returning.
            control.mkdir(parents=True)
            control_paths.append(control)
            return generator

        args = self.arguments(references=self.reference_path, warmups=1)
        with patch.object(worker, "load_config", return_value=self.config), \
                patch("graduate.feedback.requests.read_requests", return_value=[self.request]), \
                patch("graduate.feedback.collection.prepare_requests", return_value=self.prepared), \
                patch("graduate.serving.engine.load_generator", side_effect=load), \
                patch("graduate.training.checkpoint.preserve_training_rng"):
            result = worker.evaluate(args)
        self.assertTrue(generator.closed)
        self.assertEqual(generator.captures, [False, False])
        self.assertEqual(result["warmup_executions"], 1)
        self.assertEqual(result["result"]["valid_executions"], 1)
        output = Path(result["evaluation"]).parent
        self.assertFalse(control_paths[0].is_relative_to(output))
        self.assertEqual(self.config.models.draft, self.root / "released")

    def evaluation_fixture(self, generator, **arguments):
        with patch.object(worker, "load_config", return_value=self.config), \
                patch("graduate.feedback.requests.read_requests", return_value=[self.request]), \
                patch("graduate.feedback.collection.prepare_requests", return_value=self.prepared), \
                patch("graduate.serving.engine.load_generator", return_value=generator), \
                patch("graduate.training.checkpoint.preserve_training_rng"):
            return worker.evaluate(self.arguments(references=self.reference_path, warmups=1, **arguments))

    def test_warmups_and_measured_rows_record_cross_reference_differences(self):
        class VariantGenerator(FakeGenerator):
            def generate(self, prompt, *, capture):
                result = super().generate(prompt, capture=capture)
                result.response_ids = [21, 2]
                return result

        result = self.evaluation_fixture(VariantGenerator(), reference_policy="record")
        warmup = worker.read_json(result["warmups_path"])[0]
        self.assertTrue(warmup["valid"])
        self.assertFalse(warmup["canonical_match"])
        self.assertTrue(warmup["reference_warnings"])
        self.assertEqual(warmup["response_ids"], [21, 2])
        self.assertEqual(warmup["prompt_ids"], [10])
        self.assertEqual(result["result"]["reference_mismatches"], 1)
        self.assertEqual(worker.read_json(self.reference_path), self.references)

    def test_warmup_strict_failure_keeps_generated_output_and_warning(self):
        class VariantGenerator(FakeGenerator):
            def generate(self, prompt, *, capture):
                result = super().generate(prompt, capture=capture)
                result.response_ids = [21, 2]
                return result

        generator = VariantGenerator()
        with self.assertRaisesRegex(ValueError, "Warmup"):
            self.evaluation_fixture(generator)
        warmup = worker.read_json(self.root / "job/warmups.json")[0]
        self.assertFalse(warmup["valid"])
        self.assertFalse(warmup["canonical_match"])
        self.assertTrue(warmup["validation_errors"])
        self.assertEqual(generator.captures, [False])
        self.assertTrue(generator.closed)

    def test_record_still_requires_same_checkpoint_warmup_and_timed_outputs(self):
        class UnstableGenerator(FakeGenerator):
            def generate(self, prompt, *, capture):
                result = super().generate(prompt, capture=capture)
                result.response_ids = [20 + len(self.captures), 2]
                return result

        with self.assertRaisesRegex(ValueError, "timed output"):
            self.evaluation_fixture(UnstableGenerator(), reference_policy="record")
        self.assertFalse(worker.read_json(self.root / "job/warmups.json")[0]["valid"])
        self.assertTrue((self.root / "job/evaluation/raw/0000-01.json").exists())

    def test_record_warmup_does_not_introduce_a_count_equality_gate(self):
        class DifferentCountsGenerator(FakeGenerator):
            def generate(self, prompt, *, capture):
                result = super().generate(prompt, capture=capture)
                if len(self.captures) == 1:
                    result.trace = [{"accepted_draft_tokens": 0, "committed_progress": 1}] * 2
                return result

        result = self.evaluation_fixture(DifferentCountsGenerator(), reference_policy="record")
        self.assertEqual(result["result"]["status"], "completed")
        self.assertEqual(worker.read_json(result["warmups_path"])[0]["verification_calls"], 2)

    def test_wrong_reference_prompt_fails_before_warmup_or_engine_start(self):
        write_json(self.reference_path, {"dev": {**self.references["dev"], "prompt_ids": [99]}})
        with patch.object(worker, "load_config", return_value=self.config), \
                patch("graduate.feedback.requests.read_requests", return_value=[self.request]), \
                patch("graduate.feedback.collection.prepare_requests", return_value=self.prepared), \
                patch("graduate.serving.engine.load_generator") as load:
            with self.assertRaisesRegex(ValueError, "Reference input"):
                worker.evaluate(self.arguments(references=self.reference_path, reference_policy="record", warmups=1))
        load.assert_not_called()

    def event_fixture(self, name):
        event = self.root / name / "event-005"
        packet = event / "collection/0000"
        checkpoint = event / "checkpoint"
        checkpoint.mkdir(parents=True)
        alias = f"{name}:source-1"
        generation = {"request_id": "source-1", "prompt_ids": [10],
                      "response_ids": [20, 2], "finish_reason": "eos"}
        response = {**generation, "record_id": alias, "session_id": name,
                    "metadata": {"request_id": "source-1"}}
        write_json(packet / "generation.json", generation)
        write_json(packet / "response.json", response)
        write_json(event / "collection/outcomes.json", [{"request_id": "source-1",
                   "training_eligible": True, "generation_path": str(packet / "generation.json")}])
        write_json(event / "collection/result.json", {"training_responses": 1})
        write_json(event / "result.json", {"collection_path": str(event / "collection/result.json")})
        (event / "presentations.jsonl").write_text(json.dumps({"record_id": alias, "anchors": [1]}) + "\n")
        for filename in ("bindings.json", "before.json", "after.json"):
            write_json(event / "predictor" / filename, {"record_id": alias, "anchors": [1],
                                                       "seconds": len(name), "target": 1})
        history = {"rows": [{"record_id": json.dumps(["D5", alias], separators=(",", ":")),
                             "source_record_id": alias, "target": 1}],
                   "fits": [{"wall_seconds": len(name), "status": "fitted"}]}
        state = {"optimizer": {"step": 640}, "rng": {"cpu": [1, 2]}, "trainable_names": ["w"],
                 "training_mode": True, "boundary": "completed_event", "accumulation": 0,
                 "progress": {"request_offset": 640, "presentations": 1280, "optimizer_steps": 640,
                              "feedback_inputs": [], "evaluation_inputs": []},
                 "predictor_history": history}
        job = self.root / name / "receipt.json"
        write_json(job, {"status": "completed", "result": {"final_draft": str(checkpoint)}})
        return job, checkpoint, state

    def test_alias_normalization_requires_verified_source_and_token_bindings(self):
        _, checkpoint, _ = self.event_fixture("on")
        details = checks.event_records(checkpoint)
        self.assertEqual(details[2], {"on:source-1": "source-1"})
        path = checkpoint.parent / "collection/0000/response.json"
        original = worker.read_json(path)
        for changes in ({"record_id": "unrelated"}, {"response_ids": [999]},
                        {"metadata": {"request_id": "different"}}):
            write_json(path, {**original, **changes})
            with self.assertRaisesRegex(ValueError, "binding is inconsistent"):
                checks.event_records(checkpoint)

    def test_observer_comparison_keeps_scientific_order_and_reports_missing_weight_keys(self):
        on, _, left = self.event_fixture("on")
        off, _, right = self.event_fixture("off")
        weights = [WeightFile({"w": 1.0}), WeightFile({"w": 1.0})]
        with patch.object(checks, "safe_open", side_effect=weights), \
                patch.object(checks.torch, "load", side_effect=[left, right]):
            result = checks.compare_observer(on, off, self.root / "equal.json")
        self.assertEqual(result["status"], "passed")
        changed = deepcopy(right)
        changed["predictor_history"]["rows"][0]["target"] = 0
        weights = [WeightFile({"w": 1.0, "missing": 2.0}), WeightFile({"w": 1.0})]
        with patch.object(checks, "safe_open", side_effect=weights), \
                patch.object(checks.torch, "load", side_effect=[left, changed]):
            result = checks.compare_observer(on, off, self.root / "failed.json")
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any(row["path"] == "draft" for row in result["failures"]))
        self.assertTrue(any(row["path"].endswith(".target") for row in result["failures"]))
        self.assertEqual(worker.read_json(self.root / "failed.json")["status"], "failed")

    def test_unknown_session_ids_and_response_order_are_not_normalized_away(self):
        rows = [{"record_id": "known:q", "target": 1}, {"record_id": "unknown:q", "target": 0}]
        normalized = checks.normalize_history(rows, {"known:q": "q"})
        self.assertEqual([row["record_id"] for row in normalized], ["q", "unknown:q"])
        failures, counts = [], {"tensors": 0, "scalars": 0, "scalar_mismatches": 0}
        checks.compare_tree(normalized, list(reversed(normalized)), "rows", failures, counts)
        self.assertTrue(failures)

    def test_parent_gate_checks_feedback_adam_and_fitted_predictor(self):
        events = []
        for number in range(1, 5):
            directory = self.root / "parent" / f"event-{number:03d}"
            write_json(directory / "collection/outcomes.json", [
                {"request_id": f"e{number}-q{index}", "training_eligible": True}
                for index in range(128)
            ])
            events.append({"event": number, "result_path": str(directory / "result.json")})
        result = {"final_draft": str(self.root / "parent/event-004/checkpoint"),
                  "completed_events": 4, "cumulative_optimizer_steps": 512,
                  "cumulative_presentations": 1024, "events": events}
        job = self.root / "parent-job.json"
        write_json(job, {"status": "completed", "result": result})
        transitions = [{"transition": f"D{number}", "status": "completed", "rows": [
            {"record_id": json.dumps([f"D{number}", f"q{number}"], separators=(",", ":")),
             "source_record_id": f"q{number}", "anchor": 1, "position": 2,
             "features": [0.0] * 12, "target": number % 2}
        ]} for number in range(1, 5)]
        history = {
            "schema": "graduate_predictor_history_v2", "retention": "cumulative",
            "initial": None, "initial_version": None, "seed_transitions": [], "version": "P4",
            "candidate": {"feature_names": list(FEATURE_NAMES), "mean": [0.0] * 12,
                          "scale": [1.0] * 12, "coefficients": [0.0] * 12, "intercept": 0.0},
            "transitions": transitions,
            "fits": [{"status": "fitted", "completed_transition": f"D{number}",
                      "fitting_transitions": [f"D{index}" for index in range(1, number + 1)],
                      "for_event": number, "previous_version": f"P{number - 1}" if number > 1 else None,
                      "requested_version": f"P{number}", "version": f"P{number}"}
                     for number in range(1, 5)],
        }
        state = {"schema_version": 2, "boundary": "completed_event", "accumulation": 0,
                 "optimizer": {"state": {0: {"step": 512}}},
                 "progress": {"request_offset": 512, "events": events,
                              "optimizer_steps": 512, "presentations": 1024},
                 "predictor_history": history}
        with patch.object(checks.torch, "load", return_value=state):
            admitted = checks.check_parent(job, self.root / "parent-check.json")
        self.assertEqual(admitted["status"], "passed")
        self.assertEqual(admitted["eligible_responses"], 512)
        self.assertTrue(admitted["predictor_history_valid"])
        self.assertEqual(admitted["recovery_progress"]["events"], [1, 2, 3, 4])
        for problem in ("counter", "predictor", "recovery_steps", "recovery_presentations",
                        "recovery_events", "history_chain"):
            changed = deepcopy(state)
            if problem == "counter":
                changed["optimizer"]["state"][0]["step"] = 511
            elif problem == "predictor":
                changed["predictor_history"]["candidate"] = None
            elif problem == "recovery_steps":
                changed["progress"]["optimizer_steps"] = 511
            elif problem == "recovery_presentations":
                changed["progress"]["presentations"] = 1023
            elif problem == "recovery_events":
                changed["progress"]["events"] = events[:3]
            else:
                changed["predictor_history"]["fits"][3]["previous_version"] = "P1"
            with self.subTest(problem=problem), patch.object(checks.torch, "load", return_value=changed):
                rejected = checks.check_parent(job, self.root / "parent-check.json")
            self.assertEqual(rejected["status"], "failed")

    def test_scheduler_selects_at_most_one_earlier_point_per_recipe(self):
        parent = candidate_metadata("PARENT", 4, self.root / "parent")
        points = [{**candidate_metadata(recipe.name, event, self.root / recipe.name / str(event)),
                   "native_seconds": 1.0 if event in (5, 6) else 2.0}
                  for recipe in RECIPES for event in range(5, 13)]
        selected = select_candidates(parent, points)
        self.assertEqual(len(selected), 15)
        self.assertEqual(selected[0]["total_updates"], 512)
        for recipe in RECIPES:
            self.assertEqual([row["event"] for row in selected if row["trial"] == recipe.name], [12, 5])
        endpoints = {row["trial"]: row for row in selected if row["event"] == 12}
        self.assertEqual(endpoints["A1"]["total_updates"], 1024)
        self.assertEqual(endpoints["A2"]["total_updates"], 2560)

    def test_scheduler_requires_strict_improvement_and_balances_three_full_repeats(self):
        parent = candidate_metadata("PARENT", 4, self.root / "parent")
        points = [{**candidate_metadata(recipe.name, event, self.root / recipe.name / str(event)),
                   "native_seconds": 1.0}
                  for recipe in RECIPES for event in (5, 12)]
        selected = select_candidates(parent, points)
        self.assertEqual(len(selected), 8)
        order = measurement_order(selected)
        self.assertEqual(len(order), 24)
        for repeat in (1, 2, 3):
            self.assertCountEqual([item["candidate_id"] for number, item in order if number == repeat],
                                  [item["candidate_id"] for item in selected])
        self.assertEqual([item for number, item in order if number == 2], list(reversed(selected)))


if __name__ == "__main__":
    unittest.main()
