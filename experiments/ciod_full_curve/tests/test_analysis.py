"""CPU checks of selection, raw accounting and output-tolerant repeated analysis."""

import json
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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


class RemeasurementOrchestrationTests(unittest.TestCase):
    def test_eight_activations_use_record_only_single_repeats_and_rotated_exact_panel(self):
        """Exercise the production orchestrator without importing GPU packages."""
        class Config:
            def __init__(self, draft="/checkpoint/E0"):
                self.models = SimpleNamespace(target=Path("/target"), draft=Path(draft))
                self.evaluation = SimpleNamespace(repeats=99)
                self.evaluation.model_copy = lambda update: SimpleNamespace(**update)

            def model_copy(self, update):
                self.evaluation = update["evaluation"]
                return self

            def model_dump(self, mode):
                return {"serving": {"greedy": True}}

            def with_draft(self, draft):
                other = Config(draft)
                other.evaluation = self.evaluation
                return other

        calls, loadings, guards = [], [], []

        def fake_evaluate(config, prepared, output, *, references, generator, reference_policy):
            calls.append({"checkpoint": str(config.models.draft), "repeats": config.evaluation.repeats,
                          "policy": reference_policy, "ids": [request.record_id for request, _ in prepared],
                          "prompts": [prompt for _, prompt in prepared], "references": references})
            return {"status": "completed", "metrics_valid": True, "elapsed_seconds": 1, "peak_cuda_bytes": 2}

        def fake_load(config, output):
            loadings.append(str(config.models.draft))
            return nullcontext(object())

        def fake_guard(root):
            def guard(phase):
                guards.append(phase)
                return nullcontext()
            return guard

        modules = {
            "graduate.config.settings": SimpleNamespace(load_config=lambda path: Config()),
            "graduate.feedback.requests": SimpleNamespace(restore_requests=lambda rows: [
                (SimpleNamespace(record_id=row["record_id"]), row["prompt_ids"]) for row in rows]),
            "graduate.online.evaluation": SimpleNamespace(evaluate_checkpoint=fake_evaluate,
                                                          reference_input_errors=lambda prepared, references: []),
            "graduate.serving.engine": SimpleNamespace(load_generator=fake_load),
            "graduate.training.checkpoint": SimpleNamespace(preserve_training_rng=nullcontext),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            points = curve([110] + [100] * 58)
            curve_path = root / "curve.json"
            write_json(curve_path, {"points": points})
            write_json(root / "analysis" / "selection.json", {
                **select_plateau(points), "curve_sha256": sha256(curve_path), "raw_verified": True})
            references = {f"r{i}": {"record_id": f"r{i}", "prompt_ids": [i]} for i in range(256)}
            write_json(root / "E00" / "references.json", references)
            write_json(root / "E00" / "result.json", {"references_path": str(root / "E00" / "references.json")})
            write_json(root / "E00" / "inputs.json", {
                "requests": list(references.values()),
                "configuration": {"models": {"target": "/target"}, "serving": {"greedy": True}}})
            config_path = root / "config.toml"
            config_path.write_text("# fake configuration\n")
            with (patch.dict("sys.modules", modules), patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}),
                  patch("experiments.ciod_full_curve.resources.QuietServing", fake_guard),
                  patch("experiments.ciod_full_curve.remeasure.analyze_curve") as analyze):
                result = run_remeasurement(root, config_path)
                self.assertEqual(run_remeasurement(root, config_path), result)
                analyze.assert_called_once_with(root.resolve(), require_complete=True)
        self.assertEqual(len(calls), 8)
        self.assertEqual(loadings, ["/checkpoint/E01", "/checkpoint/E58", "/checkpoint/E58", "/checkpoint/E01",
                                   "/checkpoint/E01", "/checkpoint/E58", "/checkpoint/E58", "/checkpoint/E01"])
        self.assertEqual(guards, ["serving"] * 8)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["planned_timed_generations"], 2048)
        for call, planned in zip(calls, activation_plan()):
            self.assertEqual(call["repeats"], 1)
            self.assertEqual(call["policy"], "record")
            self.assertEqual(call["prompts"], [[i] for i in planned["request_ordinals"]])
            self.assertEqual(len(call["ids"]), 256)


if __name__ == "__main__":
    unittest.main()
