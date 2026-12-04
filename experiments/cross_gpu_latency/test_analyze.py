"""Independent synthetic arithmetic and raw-evidence corruption checks (CPU)."""

import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from experiments.cross_gpu_latency import analyze as analysis


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def trajectory(checkpoint, request):
    result = {"checkpoint": str(checkpoint), "record_id": request["record_id"],
            "prompt_ids": request["prompt_ids"], "response_ids": [10, 11, 99], "finish_reason": "eos",
            "output_tokens": 3, "verification_calls": 1, "accepted_draft_tokens": 1, "committed_progress": 2,
            "trace": [{"anchor_token": 10, "draft_tokens": [11], "target_argmax": [11, 99],
                       "verify_size": 2, "output_start": 0, "committed_progress": 2,
                       "accepted_draft_tokens": 1, "committed_tokens": [11, 99]}],
            "valid": True, "validation_errors": [], "request_seconds": 1.2, "native_generation_seconds": 1.0}
    if str(checkpoint).endswith("A3E12"):
        # Identical output with different native work: do not call this an output
        # mismatch merely because acceptance/count statistics differ.
        result.update(verification_calls=2, accepted_draft_tokens=0,
                      trace=[{"anchor_token": 10, "draft_tokens": [888], "target_argmax": [11, 99],
                              "verify_size": 2, "output_start": 0, "committed_progress": 1,
                              "accepted_draft_tokens": 0, "committed_tokens": [11]},
                             {"anchor_token": 11, "draft_tokens": [], "target_argmax": [99],
                              "verify_size": 1, "output_start": 1, "committed_progress": 1,
                              "accepted_draft_tokens": 0, "committed_tokens": [99]}])
    return result


def full_fixture(base):
    """Generate an internally consistent synthetic run without runner helpers."""
    root = base / "raw"
    root.mkdir()
    target = base / "target"
    save(target / "generation_config.json", {"eos_token_id": [99]})
    config = base / "config.toml"
    config.write_text(f'[models]\ntarget = "{target}"\ndraft = "{base / "A0E12"}"\n[serving]\nmax_new_tokens = 2048\nblock_size = 16\n[evaluation]\nrepeats = 3\n')
    panel = [{"record_id": f"r{i:02d}", "prompt": f"request {i}", "role": "evaluation", "prompt_ids": [1000 + i]} for i in range(64)]
    panel_path = base / "panel.json"
    save(panel_path, panel)
    checkpoints = {}
    for arm in ("A0E12", "A3E12"):
        checkpoint = base / arm
        checkpoint.mkdir()
        (checkpoint / "model.safetensors").write_bytes(b"synthetic model identity, not executable weights")
        reference_path = base / f"{arm}_references.json"
        save(reference_path, {request["record_id"]: trajectory(checkpoint, request) for request in panel})
        checkpoints[arm] = {"path": str(checkpoint), "references": str(reference_path)}
    source_root = base / "source"
    source_sha = {}
    for name in ("src/graduate/config/settings.py", "src/graduate/feedback/requests.py", "src/graduate/online/evaluation.py", "src/graduate/serving/engine.py", "experiments/cross_gpu_latency/runner.py"):
        path = source_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Synthetic source binding only\n")
        source_sha[name] = analysis.digest(path)
    inputs = {str(path): analysis.digest(path) for path in (config, panel_path, target / "generation_config.json",
              *(Path(item["references"]) for item in checkpoints.values()),
              *(Path(item["path"]) / "model.safetensors" for item in checkpoints.values()))}
    schedule = []
    for round_number in range(1, 5):
        idle_first = round_number % 2
        conditions = ("idle", "busy", "busy", "idle") if idle_first else ("busy", "idle", "idle", "busy")
        for arm, condition in zip(("A0E12", "A3E12", "A0E12", "A3E12"), conditions):
            schedule.append({"id": f"b{len(schedule) + 1:02d}", "checkpoint": arm, "pair": round_number, "condition": condition})
    plan = {"schema_version": 1, "source_root": str(source_root), "output_root": str(root),
            "source_sha256": source_sha, "input_sha256": inputs, "checkpoints": checkpoints,
            "config": str(config), "prepared_panel": str(panel_path), "schedule": schedule,
            "foreground_gpu": "GPU0", "background_gpu": "GPU1", "background_checkpoint": "A0E12",
            "warmups": 2, "foreground_requests": 64, "background_max_requests": 128,
            "foreground_scored_budget": 1024, "warmup_budget": 48, "background_generation_cap": 1024,
            "no_training": True, "timeout_seconds": 7200, "telemetry_interval_seconds": 1,
            "storage_reserve_bytes": 400_000_000_000, "peak_write_bytes": 5_000_000_000}
    save(root / "plan.json", plan)
    bindings = {**{str(source_root / name): value for name, value in source_sha.items()}, **inputs}
    non_checkpoint = {name: value for name, value in bindings.items() if not any(Path(name).is_relative_to(item["path"]) for item in checkpoints.values())}
    imported = {str(source_root / name): value for name, value in source_sha.items() if name.startswith("src/")}
    receipt = {"status": "completed", "execution_commit": "a" * 40, "plan_sha256": analysis.digest(root / "plan.json"),
               "initial_artifact_checks": bindings, "final_artifact_checks": bindings,
               "started_monotonic": 0, "ended_monotonic": 4800, "elapsed_seconds": 4800,
               "free_bytes_after": 500_000_000_000, "blocks": [], "all_worker_receipts": {}}
    telemetry, isolations = [], []

    def sample(moment, block, role_pids):
        jobs = [{"pid": str(pid + 10000), "gpu_uuid": plan[f"{role}_gpu"]} for role, pid in role_pids.items()]
        telemetry.append({"monotonic": moment, "epoch": moment, "block": block, "free_bytes": 500_000_000_000,
                          "gpus": [{"uuid": "GPU0", "memory.used": "9000"}, {"uuid": "GPU1", "memory.used": "7000"}], "jobs": jobs,
                          "allowed_worker_process_groups": list(role_pids.values())})
        isolations.append({"telemetry_monotonic": moment, "passed": True,
                           "owned_gpu_jobs": [{"pid": pid + 10000, "process_group": pid, "gpu_uuid": plan[f"{role}_gpu"]} for role, pid in role_pids.items()]})

    sample(-1, None, {})
    for block_index, spec in enumerate(schedule):
        origin = block_index * 300
        block = {**spec, "status": "completed", "workers": {}, "worker_receipts": {}}
        roles = ["foreground", "background"] if spec["condition"] == "busy" else ["foreground"]
        role_pids = {role: 100 + block_index * 2 + role_index for role_index, role in enumerate(roles)}
        for role in roles:
            directory = root / "blocks" / spec["id"] / role
            arm = spec["checkpoint"] if role == "foreground" else "A0E12"
            checkpoint = checkpoints[arm]["path"]
            rows = []
            for index in range(66 if role == "foreground" else 3):
                warmup = index < 2
                ordinal = index if warmup else (index - 2) % 64
                phase = "warmup" if warmup else role
                start = origin + (2 + index * 2 if warmup else 10.1 + ordinal * 2 if role == "foreground" else 8.1)
                duration = 0.5 if warmup else 1.0 if arm == "A0E12" else 0.9
                if not warmup and spec["condition"] == "busy":
                    duration *= 1.02 if arm == "A0E12" else 1.03
                if role == "background" and not warmup:
                    duration = 171.8
                row = trajectory(checkpoint, panel[ordinal])
                row.update(phase=phase, outer_start=start, outer_end=start + duration + 0.3,
                           request_seconds=duration + 0.3, native_generation_seconds=duration + 0.01,
                           native_interval={"start": start + 0.1, "end": start + 0.1 + duration, "error": None},
                           status="completed", capture=False, request_ordinal=0, repeat=1)
                save(directory / "observations" / f"{index:04d}.json", row)
                evaluated = {**row, "request_seconds": duration + 0.4}
                raw_path = (directory / "warmups" / "raw" / f"{ordinal:04d}-01.json" if warmup else
                            directory / "evaluation" / "raw" / f"{ordinal:04d}-01.json" if role == "foreground" else
                            directory / "evaluation" / f"{index - 2:04d}" / "raw" / "0000-01.json")
                save(raw_path, evaluated)
                save(directory / "native" / f"{index:06d}.json", {"response_ids": row["response_ids"], "trace": row["trace"]})
                save(directory / "native" / f"{index:06d}-engine.json", {"output_ids": row["response_ids"], "meta_info": {"finish_reason": {"type": "stop"}}})
                rows.append(row)
            worker = {"status": "completed", "pid": role_pids[role], "physical_gpu": plan[f"{role}_gpu"],
                      "checkpoint_id": arm, "block": spec, "optimizer_steps": 0, "feedback_captures": 0,
                      "started_monotonic": origin, "ended_monotonic": origin + 200,
                      "loading_seconds": 1, "shutdown_seconds": 1, "elapsed_seconds": 200,
                      "runtime": {"synthetic": True, "backend": "sglang_fa3", "sglang_version": "0.5.18", "torch_version": "synthetic", "draft_block_size": 16}, "checked_inputs": non_checkpoint, "actual_python_sources": imported,
                      "execution_commit": receipt["execution_commit"], "peak_cuda_bytes": 1,
                      "warmup_generations": 2, "foreground_generations": 64 if role == "foreground" else 0,
                      "background_generations": 1 if role == "background" else 0,
                      "completed_generations": len(rows), "valid_generations": len(rows), "attempted_generations": len(rows),
                      "invalid_or_unknown_generations": 0, "unattempted_foreground": 0, "unattempted_warmups": 0,
                      "native_api_seconds": sum(row["native_generation_seconds"] for row in rows),
                      "outer_request_seconds": sum(row["request_seconds"] for row in rows),
                      "observed_native_api_seconds": sum(row["native_interval"]["end"] - row["native_interval"]["start"] for row in rows)}
            save(directory / "receipt.json", worker)
            save(directory / "configuration.json", {"models": {"target": str(target), "draft": checkpoint}, "evaluation": {"repeats": 1}, "serving": {"max_new_tokens": 2048, "block_size": 16}})
            marks = {"READY": 7, "GO": 10 if role == "foreground" else 8,
                     "END": 140 if role == "foreground" else 185}
            marks.update({"START": 10.05} if role == "foreground" else {"ACTIVE": 8.19, "STOP": 140.1})
            for name, moment in marks.items():
                save(directory / f"{name}.json", {"monotonic": origin + moment, "completed_requests": 64 if role == "foreground" else 1})
            block["workers"][role] = {"pid": role_pids[role], "exit_code": 0}
            block["worker_receipts"][role] = worker
            receipt["all_worker_receipts"][f"blocks/{spec['id']}/{role}/receipt.json"] = worker
        if spec["condition"] == "busy":
            # Independent known full overlap: one long background API call spans
            # all disjoint foreground calls, so numerator equals denominator.
            fg_rows = [json.loads(path.read_text()) for path in sorted((root / "blocks" / spec["id"] / "foreground" / "observations").glob("*.json"))][2:]
            denominator = sum(row["native_interval"]["end"] - row["native_interval"]["start"] for row in fg_rows)
            block["overlap"] = {"background_native_envelope": [origin + 8.2, origin + 180.0],
                                "foreground_native_seconds_observed": denominator, "native_api_overlap_seconds": denominator,
                                "native_api_overlap_fraction": 1.0, "all_foreground_native_intervals_inside_background_envelope": True,
                                "background_requests": 1}
        receipt["blocks"].append(block)
        sample(origin + 1, spec["id"], {})
        sample(origin + 50, spec["id"], role_pids)
        sample(origin + 201, spec["id"], {})
    save(root / "receipt.json", receipt)
    for name, rows in (("telemetry.jsonl", telemetry), ("isolation_checks.jsonl", isolations)):
        (root / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    return root


class NumericalTests(unittest.TestCase):
    def test_t_constant_against_analytic_df3_cdf(self):
        x = analysis.T975_DF3 / math.sqrt(3)
        cdf = 0.5 + (math.atan(x) + x / (1 + x * x)) / math.pi
        self.assertAlmostEqual(cdf, 0.975, places=13)

    def test_log_interval_hand_computation(self):
        values = [-0.02, -0.01, 0.01, 0.02]
        result = analysis.log_interval(values)
        expected_sd = math.sqrt(0.001 / 3)
        expected_half_width = 3.182446305284263 * expected_sd / 2
        self.assertAlmostEqual(result["mean_log_ratio"], 0)
        self.assertAlmostEqual(result["log_ci95"][0], -expected_half_width)
        self.assertAlmostEqual(result["geometric_ratio_ci95"][1], math.exp(expected_half_width))
        with self.assertRaises(ValueError):
            analysis.log_interval([0] * 256)

    def test_ratio_of_sums_not_mean_ratios_and_interaction(self):
        blocks = []
        idle, busy = [1, 2, 3, 4], [2, 2, 3, 4]
        for pair, (a, b) in enumerate(zip(idle, busy), 1):
            for arm in ("A0E12", "A3E12"):
                for condition, value in (("idle", a), ("busy", b)):
                    blocks.append({"checkpoint_id": arm, "pair": pair, "condition": condition,
                                   "seconds": value * (0.8 if arm == "A3E12" else 1) * (1.1 if arm == "A3E12" and condition == "busy" else 1)})
        result = analysis.effects(blocks, "seconds")
        self.assertAlmostEqual(result["arms"]["A0E12"]["ratio_of_sums"], 1.1)
        self.assertNotAlmostEqual(result["arms"]["A0E12"]["ratio_of_sums"], 1.25)
        self.assertAlmostEqual(result["interaction"]["ratio_of_condition_ratios"], 1.1)
        self.assertEqual(result["interaction"]["interval_position_against_margin"], "wholly_outside")
        for value in result["interaction"]["paired_log_interval"]["paired_log_values"]:
            self.assertAlmostEqual(value, math.log(1.1))
        with self.assertRaises(ValueError):
            analysis.effects(blocks[:-1], "seconds")

    def test_practical_margin_inside_outside_and_boundary(self):
        for distortions, expected in (([1, 1, 1, 1], "inside"), ([1.02] * 4, "wholly_outside"),
                                      ([0.97, 0.99, 1.01, 1.03], "overlaps_boundary")):
            blocks = [{"checkpoint_id": arm, "condition": condition, "pair": pair, "seconds": distortion if arm == "A3E12" and condition == "busy" else 1.0}
                      for pair, distortion in enumerate(distortions, 1)
                      for arm in ("A0E12", "A3E12") for condition in ("idle", "busy")]
            self.assertEqual(analysis.effects(blocks, "seconds")["interaction"]["interval_position_against_margin"], expected)

    def test_overlap_retains_natural_gaps(self):
        row = lambda a, b: {"native_interval": {"start": a, "end": b}}
        result = analysis.overlap([row(1, 3), row(5, 8)], [row(0, 2), row(2.5, 6), row(7, 9)])
        self.assertAlmostEqual(result["native_api_overlap_seconds"], 3.5)
        self.assertAlmostEqual(result["native_api_overlap_fraction"], 0.7)
        self.assertTrue(result["all_foreground_native_intervals_inside_background_envelope"])
        self.assertEqual(analysis.interval_seconds([(1, 4), (2, 3), (4, 6)]), 5)

    def test_trace_acceptance_and_terminal_corruption(self):
        row = trajectory("checkpoint", {"record_id": "r", "prompt_ids": [5]})
        self.assertEqual(analysis.trace_errors(row, [99], 2048, 16), [])
        row["trace"][0]["accepted_draft_tokens"] = 2
        self.assertTrue(analysis.trace_errors(row, [99], 2048, 16))
        row = trajectory("checkpoint", {"record_id": "r", "prompt_ids": [5]})
        row["finish_reason"] = "length"
        self.assertIn("termination/EOS/cap disagreement", analysis.trace_errors(row, [99], 2048, 16))


class FullAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temp.name)
        cls.root = full_fixture(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_complete_synthetic_raw_audit_and_all_tables(self):
        output = self.base / "valid_report"
        result = analysis.analyze(self.root, output, rehash_bound_files=True)
        audit = json.loads((output / "AUDIT.json").read_text())
        self.assertTrue(result, audit["errors"][:20])
        summary = json.loads((output / "SUMMARY.json").read_text())
        self.assertEqual(summary["counts"], {"warmup": 48, "foreground": 1024, "background": 8})
        self.assertEqual(summary["fallacy_scan_coverage"], "11/11")
        self.assertEqual(len(summary["fallacy_scan"]), 11)
        self.assertEqual(len(summary["cross_checkpoint_output_differences"]), 0)
        self.assertEqual(len(summary["cross_checkpoint_count_differences"]), 64)
        self.assertEqual(summary["resources"]["gpu_memory"]["GPU1"]["observed_peak_memory_used_mib"], 7000)
        self.assertAlmostEqual(summary["overlap"][0]["observed_completed_requests_per_second"], 65 / (185 - 8.1))
        self.assertAlmostEqual(summary["effects"]["native_generation_seconds"]["arms"]["A0E12"]["ratio_of_sums"], 1.03 / 1.01)
        for filename, count in (("FOREGROUND_TIMINGS.csv", 1024), ("ALL_GENERATIONS.csv", 1080),
                                ("BLOCK_TOTALS.csv", 16), ("REQUEST_MEANS.csv", 256),
                                ("WORKER_COSTS.csv", 24), ("PAIRED_CONTRASTS.csv", 36)):
            with (output / filename).open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        report = (output / "REPORT.md").read_text()
        self.assertIn("not an exact", report.replace("not claimed as an exact", "not an exact"))
        self.assertIn("not kernel-only", report)

    def test_own_output_corruption_fails_without_selective_effects(self):
        path = self.root / "blocks/b01/foreground/observations/0002.json"
        original = path.read_text()
        try:
            row = json.loads(original)
            row["response_ids"][0] = 77
            save(path, row)
            output = self.base / "corrupt_report"
            self.assertFalse(analysis.analyze(self.root, output))
            audit = json.loads((output / "AUDIT.json").read_text())
            self.assertTrue(any("own-reference response_ids" in error for error in audit["errors"]))
            self.assertEqual(json.loads((output / "SUMMARY.json").read_text())["effects"], {})
        finally:
            path.write_text(original)

    def test_unowned_gpu_job_fails_offline_isolation_audit(self):
        path = self.root / "isolation_checks.jsonl"
        original = path.read_text()
        try:
            rows = [json.loads(line) for line in original.splitlines()]
            next(row for row in rows if row["owned_gpu_jobs"])["owned_gpu_jobs"][0]["process_group"] = 999999
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = self.base / "isolation_report"
            self.assertFalse(analysis.analyze(self.root, output))
            audit = json.loads((output / "AUDIT.json").read_text())
            self.assertTrue(any("job ownership" in error for error in audit["errors"]))
        finally:
            path.write_text(original)

    def test_report_cannot_overwrite_raw_run(self):
        with self.assertRaises(ValueError):
            analysis.analyze(self.root, self.root / "report")

    def test_failed_partial_observation_stays_in_raw_timing_table(self):
        path = self.root / "blocks/b01/foreground/observations/0002.json"
        original = path.read_text()
        try:
            row = json.loads(original)
            for name in ("response_ids", "trace", "native_generation_seconds"):
                row.pop(name)
            row.update(status="failed", valid=False, error={"type": "SyntheticFailure", "message": "no returned output"})
            save(path, row)
            output = self.base / "partial_report"
            self.assertFalse(analysis.analyze(self.root, output))
            with (output / "FOREGROUND_TIMINGS.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1024)
            failed = next(row for row in rows if row["block_id"] == "b01" and row["panel_ordinal"] == "0")
            self.assertEqual(failed["status"], "failed")
            self.assertNotEqual(failed["observed_request_seconds"], "")
            summary = json.loads((output / "SUMMARY.json").read_text())
            self.assertEqual(summary["completion_counts"]["invalid_or_unknown"], 1)
            self.assertEqual(summary["effects"], {})
        finally:
            path.write_text(original)


if __name__ == "__main__":
    unittest.main()
