"""Paired aggregation, candidate selection and explicit invalid-work handling."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.ciod_recipe_search.report import (
    build_report, canonical_sensitivity, choose_checkpoints, compare_requests, load_candidate,
    qualification_costs, qualification_markdown, reference_comparison,
    collect_reference_observations, summarize_reference_observations, validate_candidate_warmups,
)


def request_rows(times):
    return [{"record_id": str(index), "mean_native_generation_seconds": value,
             "verification_calls": 10}
            for index, value in enumerate(times)]


class ReportingTests(unittest.TestCase):
    def test_ratio_is_of_summed_request_means(self):
        # Mean request ratios would report 1.25 rather than the required 20/15.
        baseline = request_rows([10, 10])
        candidate = request_rows([5, 10])
        indices = np.array([[0, 1], [0, 0], [1, 1]])
        result = compare_requests(candidate, baseline, indices)
        self.assertAlmostEqual(result["relative_speedup"], 20 / 15)
        self.assertAlmostEqual(result["latency_reduction_percent"], 25)

    def test_bootstrap_is_paired(self):
        baseline = request_rows([1, 100, 3])
        candidate = request_rows([0.5, 50, 1.5])
        indices = np.random.default_rng(17).integers(0, 3, size=(10_000, 3))
        result = compare_requests(candidate, baseline, indices)
        self.assertEqual(result["latency_reduction_ci_low"], 50)
        self.assertEqual(result["latency_reduction_ci_high"], 50)

    def test_request_identity_mismatch_fails(self):
        baseline, candidate = request_rows([1]), request_rows([1])
        candidate[0]["record_id"] = "another"
        with self.assertRaises(ValueError):
            compare_requests(candidate, baseline, np.array([[0]]))

    def test_e4_is_a_stopping_option_for_every_recipe(self):
        candidates = [
            {"candidate_id": "E4", "trial": "PARENT", "event": 4},
            {"candidate_id": "A0_E12", "trial": "A0", "event": 12},
            {"candidate_id": "A1_E7", "trial": "A1", "event": 7},
            {"candidate_id": "A1_E12", "trial": "A1", "event": 12},
        ]
        samples = {item["candidate_id"]: request_rows([value])
                   for item, value in zip(candidates, [1, 2, 0.9, 3])}
        choices = choose_checkpoints(candidates, samples, ["A0", "A1"])
        self.assertEqual([row["candidate_id"] for row in choices], ["E4", "A1_E7"])

    def candidate(self, root, name, trial, event, *, times=(1, 2, 3)):
        evaluations = []
        for repeat, value in enumerate(times, 1):
            directory = root / name / str(repeat)
            directory.mkdir(parents=True)
            rows = [{"record_id": "q1", "request_ordinal": 0, "repeat": 1, "valid": True,
                     "native_generation_seconds": value, "request_seconds": value + 1,
                     "verification_calls": 10, "accepted_draft_tokens": 20,
                     "output_tokens": 30, "committed_progress": 30, "finish_reason": "eos"}]
            raw = {**rows[0], "checkpoint": f"/{name}/checkpoint",
                   "prompt_ids": [1, 2], "response_ids": list(range(30)), "trace": []}
            (directory / "raw.json").write_text(json.dumps(raw))
            rows[0]["raw_path"] = str(directory / "raw.json")
            references = {"q1": {"record_id": "q1", "prompt_ids": [1, 2],
                                 "response_ids": list(range(30)), "finish_reason": "eos"}}
            (directory / "references.json").write_text(json.dumps(references))
            (directory / "records.json").write_text(json.dumps(rows))
            result = {"status": "completed", "metrics_valid": True, "planned_executions": 1,
                      "checkpoint": f"/{name}/checkpoint",
                      "records_path": str(directory / "records.json"), "loading_seconds": 0,
                      "references_path": str(directory / "references.json"),
                      "elapsed_seconds": value + 1, "engine_ownership": "caller"}
            (directory / "result.json").write_text(json.dumps(result))
            evaluations.append({"path": str(directory / "result.json"), "repeat": repeat})
        return {"candidate_id": name, "trial": trial, "event": event,
                "checkpoint": f"/{name}/checkpoint", "learning_rate": 0.0003, "passes": 2,
                "total_feedback": event * 128, "total_updates": event * 128,
                "new_updates": (event - 4) * 128, "presentations": event * 256,
                "evaluations": evaluations}

    def test_average_repeats_before_counting_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate = self.candidate(Path(directory), "A0_E12", "A0", 12)
            requests, repeated, costs = load_candidate(candidate, Path(directory))
            self.assertEqual(len(requests), 1)
            self.assertEqual(len(repeated), 3)
            self.assertEqual(requests[0]["mean_native_generation_seconds"], 2)
            self.assertEqual(requests[0]["verification_calls"], 10)
            self.assertEqual([row["repeat"] for row in repeated], [1, 2, 3])

    def test_cross_activation_count_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate = self.candidate(Path(directory), "A0_E12", "A0", 12)
            path = Path(directory) / "A0_E12/2/records.json"
            rows = json.loads(path.read_text())
            rows[0]["verification_calls"] = 11
            path.write_text(json.dumps(rows))
            raw_path = path.parent / "raw.json"
            raw = json.loads(raw_path.read_text())
            raw["verification_calls"] = 11
            raw_path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "verification_calls differs"):
                load_candidate(candidate, Path(directory))

    def test_missing_native_timer_is_not_zero_latency(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate = self.candidate(Path(directory), "A0_E12", "A0", 12)
            path = Path(directory) / "A0_E12/2/records.json"
            rows = json.loads(path.read_text())
            rows[0]["native_generation_seconds"] = None
            path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "missing native timing"):
                load_candidate(candidate, Path(directory))

    def test_report_keeps_failed_candidate_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = self.candidate(root, "E4", "PARENT", 4)
            incumbent = self.candidate(root, "A0_E12", "A0", 12)
            failed = {**incumbent, "candidate_id": "A1_E12", "trial": "A1", "evaluations": []}
            manifest = {"execution_commit": "test", "bootstrap_seed": 17,
                        "request_ids": ["q1"], "candidates": [parent, incumbent, failed],
                        "trials": [{"trial": "A0", "status": "completed"},
                                   {"trial": "A1", "status": "failed"}]}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            summary = build_report(path, root / "report")
            self.assertEqual(summary["status"], "partial")
            self.assertEqual(summary["failures"][0]["candidate_id"], "A1_E12")
            self.assertEqual(len(summary["matched_e12"]), 1)
            self.assertTrue((root / "report/ALL_REPEATS.csv").exists())

    def test_missing_baseline_reports_incomplete_without_selecting_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"execution_commit": "test", "bootstrap_seed": 17,
                        "candidates": [], "trials": [{"trial": "A0", "status": "failed"}]}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            summary = build_report(path, root / "report")
            self.assertEqual(summary["status"], "incomplete_baseline")
            self.assertNotIn("matched_e12", summary)
            self.assertTrue((root / "report/REPORT.md").exists())

    def test_engineering_supplements_keep_actual_work_separate_and_unknowns_visible(self):
        supplements = [
            {"path": "/qualification/COLOCATION.json", "sha256": "tiny", "record": {
                "status": "completed_not_beneficial_for_training", "presentations": 32,
                "temporary_optimizer_steps": 16, "startup_forwards": 8, "startup_backwards": 8,
                "generations": 0, "wall_seconds": 244.462, "worker_seconds_sum": 310.589}},
            {"path": "/qualification/FULL_COLOCATION.json", "sha256": "full", "record": {
                "status": "failed", "presentations": 256, "temporary_optimizer_steps": 128,
                "planned_generations": 768, "failure": "interrupted; attempted request unknown"}},
        ]
        costs = {"qualification_supplements": supplements}
        rows = qualification_costs(costs)
        self.assertEqual([row["temporary_optimizer_steps"] for row in rows], [16, 128])
        self.assertIsNone(rows[1]["generations"])
        text = qualification_markdown(rows)
        self.assertIn("failed", text)
        self.assertIn("not recorded", text)
        self.assertIn("neither occupied GPU-card time", text)
        self.assertNotIn("768", text)
        self.assertEqual(costs["qualification_supplements"], supplements)

    def test_incomplete_report_still_publishes_engineering_costs_and_failure_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            costs = {"qualification_supplements": [{"path": "/FULL_COLOCATION.json", "sha256": "bound",
                     "record": {"status": "failed", "temporary_optimizer_steps": 128,
                                "attempts": [{"error": "retained failure", "unknown_inflight": True}]}}]}
            manifest = {"execution_commit": "test", "bootstrap_seed": 17, "candidates": [],
                        "trials": [{"trial": "A0", "status": "failed"}], "costs": costs}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            summary = build_report(path, root / "report")
            self.assertEqual(summary["costs"], costs)
            self.assertIn("FULL_COLOCATION", (root / "report/REPORT.md").read_text())
            self.assertIn("bound", (root / "report/QUALIFICATION_COSTS.csv").read_text())

    def test_same_length_different_tokens_between_global_repeats_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = self.candidate(root, "A0_E12", "A0", 12)
            path = root / "A0_E12/2/raw.json"
            raw = json.loads(path.read_text())
            raw["response_ids"][12] = 999
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "output tokens/termination differ"):
                load_candidate(candidate, root)

    def test_termination_change_between_global_repeats_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = self.candidate(root, "A0_E12", "A0", 12)
            for filename in ("raw.json", "records.json"):
                path = root / "A0_E12/2" / filename
                value = json.loads(path.read_text())
                (value[0] if isinstance(value, list) else value)["finish_reason"] = "length"
                path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "output tokens/termination differ"):
                load_candidate(candidate, root)

    def test_missing_raw_cannot_pass_repeat_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = self.candidate(root, "A0_E12", "A0", 12)
            (root / "A0_E12/2/raw.json").unlink()
            with self.assertRaises(FileNotFoundError):
                load_candidate(candidate, root)

    def test_wrong_checkpoint_is_rejected_in_raw_result_or_candidate(self):
        for target in ("raw", "result", "both", "candidate"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                candidate = self.candidate(root, "A0_E12", "A0", 12)
                if target == "candidate":
                    candidate["checkpoint"] = "/another/checkpoint"
                else:
                    files = ("raw.json", "result.json") if target == "both" else (target + ".json",)
                    for name in files:
                        path = root / "A0_E12/2" / name
                        row = json.loads(path.read_text())
                        row["checkpoint"] = "/another/checkpoint"
                        path.write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError, "checkpoint identity differs"):
                    load_candidate(candidate, root)

    def test_ordinal_and_local_repeat_are_bound_to_raw_and_execution_order(self):
        for field, change_both in (("request_ordinal", False), ("repeat", False),
                                   ("request_ordinal", True), ("repeat", True)):
            with self.subTest(field=field, both=change_both), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                candidate = self.candidate(root, "A0_E12", "A0", 12)
                path = root / "A0_E12/2/records.json"
                rows = json.loads(path.read_text())
                rows[0][field] += 1
                path.write_text(json.dumps(rows))
                if change_both:
                    raw_path = path.parent / "raw.json"
                    raw = json.loads(raw_path.read_text())
                    raw[field] += 1
                    raw_path.write_text(json.dumps(raw))
                with self.assertRaises(ValueError):
                    load_candidate(candidate, root)

    def test_one_evaluation_cannot_be_relabelled_as_three_repeats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = self.candidate(root, "A0_E12", "A0", 12)
            candidate["evaluations"][1]["path"] = candidate["evaluations"][0]["path"]
            with self.assertRaisesRegex(ValueError, "three distinct evaluations"):
                load_candidate(candidate, root)

    def test_legacy_strict_rows_derive_canonical_match_from_raw(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            requests, repeated, _ = load_candidate(self.candidate(root, "E4", "PARENT", 4), root)
            self.assertTrue(requests[0]["canonical_match"])
            self.assertEqual({row["reference_policy"] for row in repeated}, {"exact"})
            self.assertEqual(requests[0]["reference_output_tokens"], 30)

    def test_reference_comparison_reports_length_tail_and_termination(self):
        reference = {"record_id": "q", "prompt_ids": [8], "response_ids": [1, 2, 3], "finish_reason": "eos"}
        comparison = reference_comparison({"response_ids": [1, 9], "finish_reason": "length"}, reference)
        self.assertEqual(comparison["first_difference"], 1)
        self.assertEqual(comparison["mismatch_positions"], 2)
        self.assertEqual(comparison["differing_token_positions"], [1, 2])
        self.assertEqual(comparison["token_differences"][-1], {"position": 2, "actual": None, "reference": 3})
        self.assertFalse(comparison["reference_termination_match"])
        self.assertEqual(comparison["comparison_classification"], "unclassified_difference")

    def test_reference_changes_across_repeat_fail_even_if_outputs_equal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = self.candidate(root, "A0_E12", "A0", 12)
            path = root / "A0_E12/2/references.json"
            reference = json.loads(path.read_text())
            reference["q1"]["response_ids"][3] = 300
            path.write_text(json.dumps(reference))
            with self.assertRaisesRegex(ValueError, "reference_sha256 differs"):
                load_candidate(candidate, root)

    def test_different_canonical_references_between_candidates_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = self.candidate(root, "E4", "PARENT", 4)
            incumbent = self.candidate(root, "A0_E12", "A0", 12)
            for repeat in (1, 2, 3):
                path = root / "E4" / str(repeat)
                raw = json.loads((path / "raw.json").read_text())
                reference = json.loads((path / "references.json").read_text())
                raw["response_ids"][4] = reference["q1"]["response_ids"][4] = 999
                (path / "raw.json").write_text(json.dumps(raw))
                (path / "references.json").write_text(json.dumps(reference))
            manifest = {"execution_commit": "test", "bootstrap_seed": 17,
                        "candidates": [parent, incumbent], "trials": [{"trial": "A0", "status": "completed"}]}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "different canonical references"):
                build_report(path, root / "report")

    def test_warmup_uses_own_checkpoint_output_but_not_count_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = self.candidate(root, "A0_E12", "A0", 12)
            _, repeated, _ = load_candidate(candidate, root)
            raw = json.loads((root / "A0_E12/1/raw.json").read_text())
            reference = json.loads((root / "A0_E12/1/references.json").read_text())["q1"]
            warmup = {**raw, **reference_comparison(raw, reference), "scope": "warmup",
                      "candidate_id": "A0_E12", "verification_calls": 999}
            validate_candidate_warmups(candidate, repeated, [warmup])
            warmup["response_ids"][3] = 999
            with self.assertRaisesRegex(ValueError, "warmup output differs"):
                validate_candidate_warmups(candidate, repeated, [warmup])

    def test_warmup_wrong_checkpoint_is_not_accepted_as_output_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = self.candidate(root, "A0_E12", "A0", 12)
            raw = json.loads((root / "A0_E12/1/raw.json").read_text())
            raw["checkpoint"] = "/wrong/checkpoint"
            path = root / "warmups.json"
            path.write_text(json.dumps([raw]))
            manifest = {"candidates": [candidate], "reference_observations": [{
                "scope": "warmup", "candidate_id": "A0_E12", "repeat": 1,
                "path": str(path), "references": str(root / "A0_E12/1/references.json")}]}
            _, failures = collect_reference_observations(manifest, root)
            self.assertEqual(len(failures), 1)
            self.assertIn("checkpoint identity differs", failures[0]["error"])

    def test_primary_keeps_variant_and_empty_subset_has_no_estimate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = self.candidate(root, "E4", "PARENT", 4)
            incumbent = self.candidate(root, "A0_E12", "A0", 12)
            variant = self.candidate(root, "A1_E12", "A1", 12, times=(0.5, 1, 1.5))
            for repeat in (1, 2, 3):
                path = root / "A1_E12" / str(repeat) / "raw.json"
                raw = json.loads(path.read_text())
                raw["response_ids"][4] = 100
                path.write_text(json.dumps(raw))
                result_path = path.parent / "result.json"
                result = json.loads(result_path.read_text())
                result["reference_policy"] = "record"
                result_path.write_text(json.dumps(result))
            manifest = {"execution_commit": "test", "bootstrap_seed": 17, "request_ids": ["q1"],
                        "candidates": [parent, incumbent, variant], "trials": [
                            {"trial": "A0", "status": "completed"}, {"trial": "A1", "status": "completed"}]}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            summary = build_report(path, root / "report")
            self.assertEqual(summary["matched_e12"][0]["candidate_id"], "A1_E12")
            self.assertEqual(summary["matched_e12"][0]["requests"], 1)
            self.assertEqual(summary["matched_e12"][0]["latency_reduction_percent"], 50)
            subset = summary["exact_canonical_sensitivity"]
            self.assertEqual(subset["requests"], 0)
            self.assertEqual(subset["status"], "empty_common_subset")
            self.assertEqual(subset["comparisons"], [])
            self.assertIn("unclassified_difference", (root / "report/REFERENCE_DIFFERENCES.csv").read_text())

    def test_common_subset_intersects_all_candidates_without_reselecting(self):
        candidates = [{"candidate_id": name} for name in ("E4", "A0_E12", "A1_E12")]
        samples = {name: [{**row, "canonical_match": canonical} for row, canonical in
                         zip(request_rows(times), matches)]
                   for name, times, matches in [
                       ("E4", [1, 1, 1], [True, True, True]),
                       ("A0_E12", [2, 2, 2], [True, False, True]),
                       ("A1_E12", [3, 0.1, 0.1], [True, True, False])]}
        chosen = [{"candidate_id": "A1_E12", "baseline_candidate": "A0_E12", "selected_for_trial": "A1"},
                  {"candidate_id": "A0_E12", "baseline_candidate": "A0_E12", "selected_for_trial": "A0"}]
        subset = canonical_sensitivity(candidates, samples, {"best_measured": chosen}, 17)
        self.assertEqual(subset["request_ids"], ["0"])
        self.assertEqual([row["candidate_id"] for row in subset["comparisons"]], ["A1_E12", "A0_E12"])
        self.assertEqual(subset["comparisons"][0]["relative_speedup"], 2 / 3)

    def test_failed_probe_and_warmup_differences_remain_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = self.candidate(root, "A0_E12", "A0", 12)
            probe = root / "A0_E12/1/result.json"
            result = json.loads(probe.read_text())
            result.update(status="validation_failed", metrics_valid=False)
            probe.write_text(json.dumps(result))
            raw_path = probe.parent / "raw.json"
            raw = json.loads(raw_path.read_text())
            raw["response_ids"][0] = 999
            raw_path.write_text(json.dumps(raw))
            warmups = root / "warmups.json"
            warmups.write_text(json.dumps([raw]))
            manifest = {"candidates": [], "reference_observations": [
                {"scope": "probe", "trial": "A0", "event": 7, "attempt": "failed-001", "evaluation": str(probe)},
                {"scope": "warmup", "trial": "A0", "event": 12, "path": str(warmups),
                 "references": str(probe.parent / "references.json")}]}
            rows, failures = collect_reference_observations(manifest, root)
            self.assertEqual(failures, [])
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["source_status"], "validation_failed")
            summary = summarize_reference_observations(rows)
            self.assertEqual([row["canonical_mismatches"] for row in summary], [1, 1])
            self.assertEqual([row["scope"] for row in summary], ["probe", "warmup"])


if __name__ == "__main__":
    unittest.main()
