"""Paired aggregation, candidate selection and explicit invalid-work handling."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.ciod_recipe_search.report import (
    build_report, choose_checkpoints, compare_requests, load_candidate,
    qualification_costs, qualification_markdown,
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
            rows = [{"record_id": "q1", "repeat": 1, "valid": True,
                     "native_generation_seconds": value, "request_seconds": value + 1,
                     "verification_calls": 10, "accepted_draft_tokens": 20,
                     "output_tokens": 30, "committed_progress": 30, "finish_reason": "eos"}]
            (directory / "records.json").write_text(json.dumps(rows))
            result = {"status": "completed", "metrics_valid": True, "planned_executions": 1,
                      "records_path": str(directory / "records.json"), "loading_seconds": 0,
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


if __name__ == "__main__":
    unittest.main()
