"""CPU checks of selection, raw accounting and output-tolerant repeated analysis."""

import json
from pathlib import Path
import tempfile
import unittest

from experiments.ciod_full_curve.analysis import (
    analyze_curve, load_evaluation, paired_bootstrap, select_plateau,
    sha256, summarize_remeasurement, write_json,
)
from experiments.ciod_full_curve.remeasure import activation_plan, load_selection, run_remeasurement


def curve(times):
    return [{"event": event, "native_generation_seconds": time,
             "checkpoint": f"/checkpoint/E{event:02d}", "evaluation_path": f"E{event:02d}/result.json",
             "request_seconds": time + 1, "verification_calls": 256,
             "accepted_draft_tokens": 256, "accepted_draft_tokens_per_call": 1,
             "output_tokens": 512, "cumulative_training_responses": event * 128,
             "optimizer_updates": event * 128, "speedup": times[0] / time}
            for event, time in enumerate(times)]


def evaluation(directory, *, checkpoint="/checkpoint/E01", order=(0, 1, 2, 3), scale=1.0, variant=0):
    directory = Path(directory)
    records = []
    for ordinal, index in enumerate(order):
        calls = 1 + variant % 2
        tokens = [10 + index, 20 + variant] + ([30] if variant % 2 else [])
        trace = [{"accepted_draft_tokens": 1, "committed_progress": 1} for _ in range(calls)]
        row = {"record_id": f"r{index}", "request_ordinal": ordinal, "repeat": 1,
               "checkpoint": checkpoint, "prompt_ids": [100, index], "response_ids": tokens,
               "finish_reason": "eos", "trace": trace, "output_tokens": len(tokens),
               "verification_calls": calls, "accepted_draft_tokens": calls, "committed_progress": calls,
               "native_generation_seconds": scale * (index + 1), "request_seconds": scale * (index + 1) + .5,
               "valid": True, "validation_errors": []}
        raw_path = directory / "raw" / f"{ordinal:04d}-01.json"
        write_json(raw_path, row)
        records.append({**{key: value for key, value in row.items()
                          if key not in ("checkpoint", "prompt_ids", "response_ids", "trace")},
                        "raw_path": str(raw_path)})
    records_path = directory / "records.json"
    write_json(records_path, records)
    result = {"status": "completed", "metrics_valid": True, "planned_executions": len(order),
              "records_path": str(records_path), "checkpoint": checkpoint, "elapsed_seconds": 10,
              "references_path": str(directory / "references.json")}
    result_path = directory / "result.json"
    write_json(result_path, result)
    return result_path


class PlateauTests(unittest.TestCase):
    def test_requires_whole_curve(self):
        with self.assertRaisesRegex(ValueError, "E0--E58"):
            select_plateau(curve([100] * 58))

    def test_earliest_stable_event(self):
        result = select_plateau(curve([110] + [100] * 58))
        self.assertEqual(result["plateau_event"], 1)
        self.assertEqual(len(result["candidates"]), 49)

    def test_later_material_gain_breaks_early_flat(self):
        result = select_plateau(curve([110] + [100] * 19 + [97] * 39))
        self.assertEqual(result["plateau_event"], 20)
        self.assertFalse(result["candidates"][0]["qualifies"])

    def test_later_regression_also_breaks_early_flat(self):
        result = select_plateau(curve([110] + [100] * 19 + [103] * 39))
        self.assertEqual(result["plateau_event"], 20)

    def test_no_plateau_is_not_last_or_best_checkpoint(self):
        result = select_plateau(curve([200 - event for event in range(59)]))
        self.assertIsNone(result["plateau_event"])
        self.assertEqual(result["status"], "no_plateau")

    def test_single_late_spike_does_not_break_rolling_median_rule(self):
        times = [110] + [100] * 58
        times[57] = 120
        self.assertEqual(select_plateau(curve(times))["plateau_event"], 1)

    def test_candidate_must_start_by_49(self):
        times = [500 - 5 * event for event in range(50)] + [250] * 9
        self.assertIsNone(select_plateau(curve(times))["plateau_event"])

    def test_bad_native_time_rejected(self):
        points = curve([100] * 59)
        points[4]["native_generation_seconds"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            select_plateau(points)


class RawAndRepeatedTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_load_rebuilds_native_counts(self):
        path = evaluation(self.root / "evaluation", variant=1)
        _, rows, totals = load_evaluation(path, panel_size=4)
        self.assertEqual(len(rows), 4)
        self.assertEqual(totals["native_generation_seconds"], 10)
        self.assertEqual(totals["verification_calls"], 8)
        self.assertEqual(totals["output_tokens"], 12)

    def test_raw_count_tampering_rejected(self):
        path = evaluation(self.root / "evaluation")
        raw_path = path.parent / "raw" / "0000-01.json"
        raw = json.loads(raw_path.read_text())
        raw["verification_calls"] += 1
        write_json(raw_path, raw)
        with self.assertRaisesRegex(ValueError, "Raw/record"):
            load_evaluation(path, panel_size=4)

    def test_partial_panel_rejected(self):
        path = evaluation(self.root / "evaluation", order=(0, 1, 2))
        with self.assertRaisesRegex(ValueError, "once-per-request"):
            load_evaluation(path, panel_size=4)

    def repeated_manifest(self):
        manifest_path = self.root / "remeasurement" / "manifest.json"
        activations = []
        for planned in activation_plan(4):
            path = evaluation(manifest_path.parent / f"activation-{planned['activation']}",
                              checkpoint=f"/checkpoint/{planned['arm']}", order=planned["request_ordinals"],
                              scale=1 if planned["arm"] == "A" else .9,
                              variant=planned["pair"] + (planned["arm"] == "B"))
            activations.append({**planned, "checkpoint": f"/checkpoint/{planned['arm']}",
                                "evaluation_path": str(path), "loading_seconds": 2.0,
                                "activation_elapsed_seconds": 20.0})
        write_json(manifest_path, {"status": "completed", "activations": activations})
        return manifest_path

    def test_repeat_outputs_counts_and_lengths_may_vary(self):
        result = summarize_remeasurement(self.repeated_manifest(), panel_size=4)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["arm_totals"]["A"]["verification_calls"], 6)
        self.assertEqual(result["arm_totals"]["A"]["output_tokens"], 10)
        self.assertEqual(result["within_checkpoint_requests_with_varying_outputs"], 8)
        self.assertEqual(result["paired_outputs_with_different_tokens"], 16)
        self.assertAlmostEqual(result["comparison"]["second_time_reduction_percent"], 10)
        self.assertEqual(result["timed_generations"], 32)

    def test_repeat_panel_prompt_difference_rejected(self):
        path = self.repeated_manifest()
        raw_path = path.parent / "activation-8" / "raw" / "0000-01.json"
        raw = json.loads(raw_path.read_text())
        raw["prompt_ids"] += [55]
        write_json(raw_path, raw)
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            summarize_remeasurement(path, panel_size=4)

    def test_repeat_order_must_be_balanced(self):
        path = self.repeated_manifest()
        manifest = json.loads(path.read_text())
        manifest["activations"][2:4] = reversed(manifest["activations"][2:4])
        write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "AB, BA"):
            summarize_remeasurement(path, panel_size=4)

    def test_incremental_analysis_cannot_seal_selection(self):
        write_json(self.root / "curve.json", {"points": curve([110, 105, 102])})
        result = analyze_curve(self.root, verify_raw=False, make_plot=False)
        self.assertEqual(result["selection"]["status"], "pending_complete_curve")
        self.assertFalse((self.root / "analysis" / "selection.json").exists())
        self.assertTrue((self.root / "analysis" / "REPORT.md").is_file())

    def test_complete_unverified_analysis_cannot_seal_selection(self):
        write_json(self.root / "curve.json", {"points": curve([110] + [100] * 58)})
        analyze_curve(self.root, verify_raw=False, make_plot=False)
        self.assertFalse((self.root / "analysis" / "selection.json").exists())

    def test_no_plateau_skips_native_execution(self):
        points = curve([200 - event for event in range(59)])
        curve_path = self.root / "curve.json"
        write_json(curve_path, {"points": points})
        write_json(self.root / "analysis" / "selection.json", {
            **select_plateau(points), "curve_sha256": sha256(curve_path), "raw_verified": True})
        config_path = self.root / "unused.toml"
        config_path.write_text("not parsed because no checkpoint was selected\n")
        result = run_remeasurement(self.root, config_path)
        self.assertEqual(result["status"], "skipped_no_plateau")
        self.assertEqual(result["planned_timed_generations"], 0)
        self.assertEqual(result["activations"], [])

    def test_changed_curve_invalidates_selection(self):
        points = curve([100] * 59)
        path = self.root / "curve.json"
        write_json(path, {"points": points})
        write_json(self.root / "analysis" / "selection.json", {
            **select_plateau(points), "curve_sha256": sha256(path), "raw_verified": True})
        points[3]["native_generation_seconds"] = 99
        write_json(path, {"points": points})
        with self.assertRaisesRegex(ValueError, "unchanged"):
            load_selection(self.root)


class BootstrapAndOrderTests(unittest.TestCase):
    def test_pair_orders_rotations_and_coverage(self):
        plan = activation_plan()
        self.assertEqual("".join(row["arm"] for row in plan), "ABBAABBA")
        self.assertEqual([plan[index]["request_rotation"] for index in (0, 2, 4, 6)], [0, 64, 128, 192])
        for row in plan:
            self.assertEqual(sorted(row["request_ordinals"]), list(range(256)))
        for index in (0, 2, 4, 6):
            self.assertEqual(plan[index]["request_ordinals"], plan[index + 1]["request_ordinals"])

    def test_bootstrap_uses_ratio_of_totals(self):
        result = paired_bootstrap([1, 100], [1, 50], draws=100)
        self.assertAlmostEqual(result["first_over_second_time_ratio"], 101 / 51)
        self.assertAlmostEqual(result["second_time_reduction_percent"], 100 * 50 / 101)

    def test_bootstrap_is_paired_and_reproducible(self):
        first = paired_bootstrap([1, 2, 3, 4], [.9, 1.8, 2.7, 3.6])
        second = paired_bootstrap([1, 2, 3, 4], [.9, 1.8, 2.7, 3.6])
        self.assertEqual(first, second)
        for bound in first["time_reduction_percent_95_percent_interval"]:
            self.assertAlmostEqual(bound, 10)


if __name__ == "__main__":
    unittest.main()
