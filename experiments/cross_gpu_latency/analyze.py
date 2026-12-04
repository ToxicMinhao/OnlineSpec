"""CPU-only audit and analysis of the sealed cross-GPU latency experiment.

Usage: python -m experiments.cross_gpu_latency.analyze --input RUN --output REPORT
Original outputs are read only. Absolute source paths can be relocated with
--path-map /original/root=/local/root. The analysis never launches a model.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import tomllib


T975_DF3 = 3.182446305284263
COUNTS = ("output_tokens", "verification_calls", "accepted_draft_tokens", "committed_progress")
IDENTITY = ("checkpoint", "record_id", "prompt_ids", "response_ids", "finish_reason", *COUNTS)
TIMERS = ("native_generation_seconds", "observed_request_seconds", "evaluation_request_seconds")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def known_sum(values):
    """Keep partial costs visible; missing values are separately audit failures."""
    return sum(value for value in values if type(value) in (int, float) and math.isfinite(value))


def close(a, b):
    return type(a) in (int, float) and type(b) in (int, float) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8)


def same_measurement(actual, expected):
    if type(expected) is float:
        return close(actual, expected)
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(same_measurement(a, b) for a, b in zip(actual, expected))
    return actual == expected


def log_interval(values):
    """Four block-pair contrasts, not 256 independent request replicates."""
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError("Exactly four finite paired log contrasts are required")
    mean = statistics.mean(values)
    se = statistics.stdev(values) / 2
    bounds = [mean - T975_DF3 * se, mean + T975_DF3 * se]
    return {"n_pairs": 4, "df": 3, "paired_log_values": values,
            "mean_log_ratio": mean, "standard_error_log": se, "t975": T975_DF3,
            "log_ci95": bounds, "geometric_ratio": math.exp(mean),
            "geometric_ratio_ci95": [math.exp(value) for value in bounds],
            "change_percent_ci95": [100 * math.expm1(value) for value in bounds]}


def effects(blocks, timer):
    """Ratio-of-sums point estimate plus explicitly distinct geometric t interval."""
    indexed = {(row["checkpoint_id"], row["condition"], row["pair"]): row[timer]
               for row in blocks}
    required = {(arm, condition, pair) for arm in ("A0E12", "A3E12")
                for condition in ("idle", "busy") for pair in range(1, 5)}
    if len(blocks) != 16 or set(indexed) != required or not all(positive(v) for v in indexed.values()):
        raise ValueError("Complete positive sixteen-block timing is required")
    result = {"timer": timer, "arms": {}}
    for arm in ("A0E12", "A3E12"):
        idle = [indexed[arm, "idle", pair] for pair in range(1, 5)]
        busy = [indexed[arm, "busy", pair] for pair in range(1, 5)]
        ratio = sum(busy) / sum(idle)
        result["arms"][arm] = {"idle_sum_seconds": sum(idle), "busy_sum_seconds": sum(busy),
                               "ratio_of_sums": ratio, "change_percent": 100 * (ratio - 1),
                               "within_pair_ratios": [b / i for b, i in zip(busy, idle)],
                               "paired_log_interval": log_interval([math.log(b / i) for b, i in zip(busy, idle)])}
    ratios = {condition: sum(indexed["A3E12", condition, pair] for pair in range(1, 5)) /
              sum(indexed["A0E12", condition, pair] for pair in range(1, 5)) for condition in ("idle", "busy")}
    interactions = [math.log(indexed["A3E12", "busy", pair] / indexed["A0E12", "busy", pair]) -
                    math.log(indexed["A3E12", "idle", pair] / indexed["A0E12", "idle", pair])
                    for pair in range(1, 5)]
    interval = log_interval(interactions)
    lo, hi = interval["geometric_ratio_ci95"]
    margin_position = "inside" if lo >= 0.995 and hi <= 1.005 else "wholly_outside" if lo > 1.005 or hi < 0.995 else "overlaps_boundary"
    interpretation = {
        "inside": "The model-based interval lies inside the discussion margin; this bounded result does not automatically establish a scheduling policy.",
        "wholly_outside": "The model-based interval lies wholly beyond the discussion margin, supporting material relative-latency ratio distortion in this bounded comparison; this does not supply a universal correction or imply that checkpoint ordering reverses.",
        "overlaps_boundary": "The model-based interval overlaps a boundary of the discussion margin; small relative-latency ratio distortion is unresolved.",
    }[margin_position]
    result["interaction"] = {"condition_A3_over_A0_ratio_of_sums": ratios,
                             "ratio_of_condition_ratios": ratios["busy"] / ratios["idle"],
                             "ratio_distortion_percent": 100 * (ratios["busy"] / ratios["idle"] - 1),
                             "paired_log_interval": interval,
                             "discussion_ratio_margin": [0.995, 1.005],
                             "interval_inside_discussion_margin": lo >= 0.995 and hi <= 1.005,
                             "interval_position_against_margin": margin_position,
                             "interpretation": interpretation}
    return result


def merged_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not (math.isfinite(start) and math.isfinite(end) and start <= end):
            raise ValueError("Invalid interval")
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def interval_seconds(intervals):
    return sum(end - start for start, end in merged_intervals(intervals))


def overlap(foreground, background):
    fg = [(row["native_interval"]["start"], row["native_interval"]["end"]) for row in foreground]
    bg = [(row["native_interval"]["start"], row["native_interval"]["end"]) for row in background]
    if not fg or not bg:
        raise ValueError("Both foreground and background API intervals are required")
    intersections = [(max(a, c), min(b, d)) for a, b in fg for c, d in bg if max(a, c) < min(b, d)]
    seconds, denominator = interval_seconds(intersections), interval_seconds(fg)
    envelope = [min(a for a, _ in bg), max(b for _, b in bg)]
    return {"background_native_envelope": envelope,
            "foreground_native_seconds_observed": denominator,
            "native_api_overlap_seconds": seconds, "native_api_overlap_fraction": seconds / denominator,
            "all_foreground_native_intervals_inside_background_envelope": all(envelope[0] <= a <= b <= envelope[1] for a, b in fg),
            "background_requests": len(bg)}


def trace_errors(row, stops, max_tokens, block_size):
    """Independent arithmetic audit of saved native verification, without model loading."""
    errors = []
    response = row["response_ids"]
    trace = row["trace"]
    if (not response or any(type(token) is not int or token < 0 for token in response)
            or len(response) > max_tokens or any(token in stops for token in response[:-1])):
        errors.append("invalid output tokens or early EOS")
    if not response:
        return errors
    eos = response[-1] in stops
    if not ((eos and row["finish_reason"] == "eos") or
            (not eos and row["finish_reason"] == "length" and len(response) == max_tokens)):
        errors.append("termination/EOS/cap disagreement")
    offset = 0
    for index, block in enumerate(trace):
        candidates = [block["anchor_token"], *block["draft_tokens"]]
        target = block["target_argmax"]
        if (not 1 <= len(candidates) <= block_size or len(candidates) != block["verify_size"]
                or len(target) != len(candidates) or any(type(token) is not int or token < 0 for token in candidates + target)):
            errors.append(f"block {index} malformed")
            continue
        accepted = 0
        for draft, answer in zip(candidates[1:], target):
            if draft != answer:
                break
            accepted += 1
        progress = min(accepted + 1, len(response) - 1 - offset)
        if (progress <= 0 or block["output_start"] != offset or block["committed_progress"] != progress
                or block["accepted_draft_tokens"] != min(accepted, progress)
                or candidates[:progress] != response[offset:offset + progress]
                or target[:progress] != response[offset + 1:offset + progress + 1]
                or block["committed_tokens"] != target[:progress]):
            errors.append(f"block {index} acceptance/prefix/commit disagreement")
        offset += progress
    if (offset != len(response) - 1 or row["verification_calls"] != len(trace)
            or row["output_tokens"] != len(response)
            or row["accepted_draft_tokens"] != sum(block["accepted_draft_tokens"] for block in trace)
            or row["committed_progress"] != offset):
        errors.append("trace coverage/count disagreement")
    return errors


class Audit:
    def __init__(self, mappings=()):
        self.errors, self.warnings, self.manifest = [], [], {}
        self.checks = 0
        self.mappings = sorted(mappings, key=lambda item: len(item[0]), reverse=True)

    def require(self, condition, message):
        self.checks += 1
        if not condition:
            self.errors.append(message)
        return bool(condition)

    def resolve(self, path):
        path = Path(path)
        for old, new in self.mappings:
            try:
                return Path(new) / path.relative_to(old)
            except ValueError:
                pass
        return path

    def read(self, path):
        path = self.resolve(path)
        try:
            data = path.read_bytes()
            self.manifest[str(path)] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            return tomllib.loads(data.decode()) if path.suffix == ".toml" else json.loads(data)
        except (OSError, ValueError) as error:
            self.require(False, f"Cannot read {path}: {error}")
            return None


def expected_schedule():
    result = []
    for pair in range(1, 5):
        order = (("A0E12", "idle"), ("A3E12", "busy"), ("A0E12", "busy"), ("A3E12", "idle")) if pair % 2 else (
            ("A0E12", "busy"), ("A3E12", "idle"), ("A0E12", "idle"), ("A3E12", "busy"))
        result.extend((arm, pair, condition) for arm, condition in order)
    return result


def csv_write(path, rows):
    names = list(dict.fromkeys(name for row in rows for name in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, tuple)) else value
                             for name, value in row.items()})


def audit_worker(audit, root, spec, role, plan, panel, references, stops, config):
    directory = root / "blocks" / spec["id"] / role
    receipt = audit.read(directory / "receipt.json")
    if receipt is None:
        return [], {}, {}
    prefix = f"{spec['id']}/{role}"
    checkpoint_id = spec["checkpoint"] if role == "foreground" else "A0E12"
    checkpoint = plan["checkpoints"][checkpoint_id]["path"]
    audit.require(receipt.get("status") == "completed", f"{prefix}: worker not completed")
    audit.require(receipt.get("physical_gpu") == plan[f"{role}_gpu"], f"{prefix}: physical GPU identity")
    audit.require(receipt.get("checkpoint_id") == checkpoint_id, f"{prefix}: checkpoint identity")
    audit.require(receipt.get("optimizer_steps") == 0 and receipt.get("feedback_captures") == 0, f"{prefix}: forbidden updates/capture")
    audit.require(receipt.get("block") == spec, f"{prefix}: sealed block identity")
    audit.require(positive(receipt.get("elapsed_seconds")) and positive(receipt.get("loading_seconds")), f"{prefix}: lifetime/loading cost")
    audit.require(positive(receipt.get("elapsed_seconds")) and math.isclose(receipt["elapsed_seconds"], receipt.get("ended_monotonic", 0) - receipt.get("started_monotonic", 0), abs_tol=0.001), f"{prefix}: worker elapsed consistency")
    audit.require(bool(receipt.get("runtime")), f"{prefix}: native runtime identity missing")
    audit.require({"backend", "sglang_version", "torch_version", "draft_block_size"} <= set(receipt.get("runtime", {})), f"{prefix}: native runtime version/algorithm identity")
    expected_inputs = {**{str(Path(plan["source_root"]) / name): value for name, value in plan["source_sha256"].items()}, **plan["input_sha256"]}
    checkpoint_roots = [Path(item["path"]) for item in plan["checkpoints"].values()]
    non_checkpoint = {name: value for name, value in expected_inputs.items()
                      if not any(Path(name).is_relative_to(path) for path in checkpoint_roots)}
    audit.require(receipt.get("checked_inputs") == non_checkpoint, f"{prefix}: worker input/source checks differ")
    expected_python = {str(Path(plan["source_root"]) / name): plan["source_sha256"].get(name)
                       for name in ("src/graduate/config/settings.py", "src/graduate/feedback/requests.py",
                                    "src/graduate/online/evaluation.py", "src/graduate/serving/engine.py")}
    audit.require(receipt.get("actual_python_sources") == expected_python and all(expected_python.values()), f"{prefix}: actually imported source identity")
    worker_config = audit.read(directory / "configuration.json")
    if worker_config:
        audit.require(worker_config["models"]["draft"] == checkpoint and worker_config["models"]["target"] == config["models"]["target"], f"{prefix}: configured models")
        audit.require(worker_config["evaluation"]["repeats"] == 1, f"{prefix}: configured repeats")
        audit.require(all(worker_config["serving"].get(key) == value for key, value in config["serving"].items()), f"{prefix}: unchanged serving settings")
    markers = {name: audit.read(directory / f"{name}.json") for name in ("READY", "GO", "END")}
    if role == "foreground":
        markers["START"] = audit.read(directory / "START.json")
    else:
        markers.update({name: audit.read(directory / f"{name}.json") for name in ("ACTIVE", "STOP")})
    observations = []
    paths = sorted((directory / "observations").glob("*.json"))
    audit.require(bool(paths), f"{prefix}: no observations")
    for index, path in enumerate(paths):
        row = audit.read(path)
        if row is None:
            continue
        try:
            phase = "warmup" if index < 2 else role
            ordinal = index if index < 2 else (index - 2) % 64
            request = panel[ordinal]
            audit.require(row.get("phase") == phase, f"{prefix}/{index}: phase/order")
            audit.require(row.get("status") == "completed" and row.get("valid") is True and row.get("validation_errors") == [], f"{prefix}/{index}: native/own validation status")
            audit.require(row.get("capture") is False, f"{prefix}/{index}: capture enabled")
            audit.require(row["record_id"] == request["record_id"] and row["prompt_ids"] == request["prompt_ids"], f"{prefix}/{index}: exact panel/order")
            audit.require(row["checkpoint"] == checkpoint, f"{prefix}/{index}: checkpoint path")
            reference = references[checkpoint_id][row["record_id"]]
            for field in IDENTITY:
                audit.require(row[field] == reference[field], f"{prefix}/{index}: own-reference {field}")
            for error in trace_errors(row, stops, config["serving"]["max_new_tokens"], config["serving"]["block_size"]):
                audit.require(False, f"{prefix}/{index}: {error}")
            native = row["native_interval"]
            audit.require(native.get("error") is None and row["outer_start"] <= native["start"] < native["end"] <= row["outer_end"], f"{prefix}/{index}: observed timer nesting")
            audit.require(positive(row["native_generation_seconds"]) and row["native_generation_seconds"] <= row["request_seconds"], f"{prefix}/{index}: positive native/outer timers")
            audit.require(close(row["request_seconds"], row["outer_end"] - row["outer_start"]), f"{prefix}/{index}: outer timer arithmetic")
            # Parent native timer includes the Python instrumentation wrapper.
            audit.require(native["end"] - native["start"] <= row["native_generation_seconds"] + 1e-6, f"{prefix}/{index}: native interval exceeds parent timer")
            raw = (directory / "warmups" / "raw" / f"{ordinal:04d}-01.json" if phase == "warmup" else
                   directory / "evaluation" / "raw" / f"{ordinal:04d}-01.json" if role == "foreground" else
                   directory / "evaluation" / f"{index - 2:04d}" / "raw" / "0000-01.json")
            evaluated = audit.read(raw)
            engine = audit.read(directory / "native" / f"{index:06d}-engine.json")
            native_trace = audit.read(directory / "native" / f"{index:06d}.json")
            if evaluated is not None:
                for field in (*IDENTITY, "trace", "native_generation_seconds"):
                    audit.require(row[field] == evaluated[field], f"{prefix}/{index}: evaluator/observer {field}")
                audit.require(evaluated.get("valid") is True and evaluated.get("validation_errors") == [], f"{prefix}/{index}: evaluator status")
                audit.require(positive(evaluated["request_seconds"]) and evaluated["request_seconds"] >= row["request_seconds"], f"{prefix}/{index}: evaluator outer timer")
            if engine is not None:
                audit.require(engine["output_ids"] == row["response_ids"], f"{prefix}/{index}: original engine output")
                audit.require(engine["meta_info"]["finish_reason"]["type"] == ("stop" if row["finish_reason"] == "eos" else "length"), f"{prefix}/{index}: engine termination")
            if native_trace is not None:
                audit.require(native_trace["response_ids"] == row["response_ids"] and native_trace["trace"] == row["trace"], f"{prefix}/{index}: original native trace")
            row = {**row, "block_id": spec["id"], "pair": spec["pair"], "condition": spec["condition"],
                   "checkpoint_id": checkpoint_id, "worker_role": role, "observation_index": index,
                   "panel_ordinal": ordinal, "raw_local_path": str(path),
                   "observed_request_seconds": row["request_seconds"],
                   "evaluation_request_seconds": evaluated["request_seconds"] if evaluated else None}
            observations.append(row)
        except (KeyError, TypeError, ValueError, IndexError) as error:
            audit.require(False, f"{prefix}/{index}: malformed raw row: {error}")
            observations.append({**row, "block_id": spec["id"], "pair": spec["pair"], "condition": spec["condition"],
                                 "checkpoint_id": checkpoint_id, "worker_role": role, "observation_index": index,
                                 "panel_ordinal": index if index < 2 else (index - 2) % 64,
                                 "raw_local_path": str(path), "observed_request_seconds": row.get("request_seconds"),
                                 "evaluation_request_seconds": None})
    phases = Counter(row.get("phase", "unknown") for row in observations)
    audit.require(phases["warmup"] == 2, f"{prefix}: expected two warmups")
    audit.require(phases["foreground"] == (64 if role == "foreground" else 0), f"{prefix}: scored coverage")
    audit.require(0 < phases["background"] <= 128 if role == "background" else phases["background"] == 0, f"{prefix}: background cap/coverage")
    for phase in ("warmup", "foreground", "background"):
        audit.require(receipt.get(f"{phase}_generations") == phases[phase], f"{prefix}: receipt {phase} count")
    audit.require(receipt.get("valid_generations") == len(observations) == receipt.get("completed_generations") and receipt.get("invalid_or_unknown_generations") == 0, f"{prefix}: completion/validity counts")
    audit.require(receipt.get("attempted_generations") == len(observations), f"{prefix}: attempted coverage")
    audit.require(receipt.get("unattempted_warmups") == 0 and receipt.get("unattempted_foreground") == 0, f"{prefix}: no missing planned executions")
    for key, timer in (("native_api_seconds", "native_generation_seconds"), ("outer_request_seconds", "observed_request_seconds")):
        audit.require(close(receipt.get(key), known_sum(row.get(timer) for row in observations)), f"{prefix}: cost sum {key}")
    audit.require(close(receipt.get("observed_native_api_seconds"), known_sum(row["native_interval"]["end"] - row["native_interval"]["start"] for row in observations if row.get("native_interval"))), f"{prefix}: observed native interval sum")
    if observations and all(value is not None for value in markers.values()) and all("outer_start" in row and "outer_end" in row for row in observations):
        ready, go, end = (markers[name]["monotonic"] for name in ("READY", "GO", "END"))
        audit.require(receipt["started_monotonic"] <= ready <= go <= end <= receipt["ended_monotonic"], f"{prefix}: marker ordering")
        audit.require(all(row["outer_end"] <= ready for row in observations if row["phase"] == "warmup"), f"{prefix}: warmups completed before readiness")
        audit.require(all(go <= row["outer_start"] <= row["outer_end"] <= end for row in observations if row["phase"] != "warmup"), f"{prefix}: active scoring boundaries")
        audit.require(markers["END"].get("completed_requests") == phases[role], f"{prefix}: END count")
        scored = [row for row in observations if row.get("phase") == "foreground"]
        if role == "foreground" and scored:
            audit.require(go <= markers["START"]["monotonic"] <= min(row["outer_start"] for row in scored), f"{prefix}: foreground release/start ordering")
    return observations, receipt, markers


def fallacy_scan(primary):
    heterogeneous = any(min(row["within_pair_ratios"]) < 1 < max(row["within_pair_ratios"])
                        for row in primary["arms"].values()) if primary else None
    return [
        {"id": 1, "name": "Simpson's paradox", "assessment": f"Per-arm, per-round and per-request results retained; round sign heterogeneity={heterogeneous}. Aggregate time ratios weight slow requests more; no uniform request effect inferred."},
        {"id": 2, "name": "Ecological fallacy", "assessment": "Block ratios describe this fixed panel; request rows are descriptive and not independent run replications."},
        {"id": 3, "name": "Berkson's paradox", "assessment": "A3 was selected from a prior development search, and the 64 requests are reused development data; selection limits generalization."},
        {"id": 4, "name": "Collider bias", "assessment": "No post-outcome timing, overlap or output filtering; any incomplete/invalid cell prevents a complete primary comparison."},
        {"id": 5, "name": "Base rate neglect", "assessment": "Not a diagnostic-probability claim; all foreground/background/warmup counts and completion denominators are reported."},
        {"id": 6, "name": "Regression to the mean", "assessment": "Historical A3 lead is context only. New idle blocks are the paired controls; no historical-vs-current improvement attribution."},
        {"id": 7, "name": "Survivorship bias", "assessment": "All 16 scheduled cells, raw rows, worker receipts and failures audited; failed/incomplete comparisons are withheld, never silently excluded."},
        {"id": 8, "name": "Look-elsewhere effect", "assessment": "Two arm effects and one interaction were specified. Their intervals are unadjusted, not simultaneous coverage; outer timers are descriptive sensitivity outcomes."},
        {"id": 9, "name": "Garden of forking paths", "assessment": "Fixed schedule/ratio-of-sums/log t analysis and 0.5% discussion margin; no timing correction, request bootstrap, outlier removal or automatic policy decision."},
        {"id": 10, "name": "Correlation versus causation", "assessment": "Busy condition is manipulated with balanced fixed ordering; four sequential rounds cannot rule out drift, serial correlation or carryover. Hardware/workload transfer is untested."},
        {"id": 11, "name": "Reverse causality", "assessment": "Busy starts before foreground timing. Actual background count is stopped by foreground completion, so count/rate is descriptive and not an exogenous dose-effect predictor."},
    ]


def analyze(root, output, mappings=(), rehash_bound_files=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if root == output or output.is_relative_to(root):
        raise ValueError("Report output must be outside the immutable raw run directory")
    output.mkdir(parents=True, exist_ok=False)
    audit = Audit(mappings)
    plan, receipt = audit.read(root / "plan.json"), audit.read(root / "receipt.json")
    if plan is None or receipt is None:
        write_json(output / "AUDIT.json", {"passed": False, "errors": audit.errors})
        return False
    audit.require(receipt.get("status") == "completed", "Controller did not complete")
    audit.require(receipt.get("plan_sha256") == digest(root / "plan.json"), "Copied plan bytes differ from launch plan SHA256")
    audit.require([(row["checkpoint"], row["pair"], row["condition"]) for row in plan["schedule"]] == expected_schedule(), "Sealed balanced schedule")
    audit.require(len({row["id"] for row in plan["schedule"]}) == 16, "Sixteen distinct block identities")
    for key, value in {"warmups": 2, "foreground_requests": 64, "background_max_requests": 128,
                       "background_checkpoint": "A0E12", "foreground_scored_budget": 1024,
                       "warmup_budget": 48, "background_generation_cap": 1024, "no_training": True}.items():
        audit.require(plan.get(key) == value, f"Fixed plan field {key}")
    expected_bindings = {**{str(Path(plan["source_root"]) / key): value for key, value in plan["source_sha256"].items()}, **plan["input_sha256"]}
    audit.require(receipt.get("initial_artifact_checks") == expected_bindings, "Initial complete file-identity checks")
    audit.require(receipt.get("final_artifact_checks") == expected_bindings, "Final complete file-identity checks")
    for checkpoint, item in plan["checkpoints"].items():
        bound = [name for name in plan["input_sha256"] if Path(name).is_relative_to(item["path"])]
        audit.require(bool(bound) and any(name.endswith((".safetensors", ".bin")) for name in bound), f"{checkpoint}: sealed weight files missing")
    if rehash_bound_files:
        for path, expected in expected_bindings.items():
            try:
                audit.require(digest(audit.resolve(path)) == expected, f"Current artifact differs: {path}")
            except OSError as error:
                audit.require(False, f"Cannot rehash {path}: {error}")
    config, panel = audit.read(plan["config"]), audit.read(plan["prepared_panel"])
    references = {arm: audit.read(item["references"]) for arm, item in plan["checkpoints"].items()}
    if config is None or panel is None or any(value is None for value in references.values()):
        write_json(output / "AUDIT.json", {"passed": False, "errors": audit.errors})
        return False
    generation_path = str(Path(config["models"]["target"]) / "generation_config.json")
    generation = audit.read(generation_path)
    audit.require(generation_path in plan["input_sha256"], "Target EOS configuration must be sealed")
    stops = generation["eos_token_id"] if generation else []
    stops = [stops] if type(stops) is int else stops
    audit.require(bool(stops) and all(type(token) is int and token >= 0 for token in stops), "Target EOS token identities")
    audit.require(len(panel) == 64 and len({row["record_id"] for row in panel}) == 64, "64 distinct fixed requests")
    for arm, rows in references.items():
        audit.require(set(rows) == {row["record_id"] for row in panel}, f"{arm}: reference panel coverage")
        for request in panel:
            row = rows.get(request["record_id"], {})
            audit.require(row.get("valid") is True and row.get("prompt_ids") == request["prompt_ids"] and row.get("checkpoint") == plan["checkpoints"][arm]["path"], f"{arm}/{request['record_id']}: retained own reference identity")
            try:
                for error in trace_errors(row, stops, config["serving"]["max_new_tokens"], config["serving"]["block_size"]):
                    audit.require(False, f"{arm}/{request['record_id']}: retained {error}")
            except (KeyError, TypeError, ValueError) as error:
                audit.require(False, f"{arm}: malformed retained reference: {error}")
    # Authenticate all small inputs that were actually loaded, even when bulk
    # checkpoint/source rehash is omitted after a verified transfer.
    for path, expected in plan["input_sha256"].items():
        entry = audit.manifest.get(str(audit.resolve(path)))
        if entry is not None:
            audit.require(entry["sha256"] == expected, f"Loaded sealed input hash differs: {path}")
    all_rows, blocks, workers, overlaps = [], [], [], []
    controller_blocks = {row["id"]: row for row in receipt.get("blocks", [])}
    all_worker_receipts = receipt.get("all_worker_receipts", {})
    for spec in plan["schedule"]:
        block = controller_blocks.get(spec["id"], {})
        audit.require(block.get("status") == "completed", f"{spec['id']}: controller block completion")
        gathered, markers = {}, {}
        roles = ("foreground", "background") if spec["condition"] == "busy" else ("foreground",)
        for role in roles:
            rows, worker, marks = audit_worker(audit, root, spec, role, plan, panel, references, stops, config)
            gathered[role], markers[role] = rows, marks
            all_rows.extend(rows)
            if worker:
                audit.require(block.get("worker_receipts", {}).get(role) == worker, f"{spec['id']}/{role}: controller copy of worker receipt")
                audit.require(all_worker_receipts.get(f"blocks/{spec['id']}/{role}/receipt.json") == worker, f"{spec['id']}/{role}: final worker inventory")
                audit.require(worker.get("execution_commit") == receipt.get("execution_commit") and bool(worker.get("execution_commit")), f"{spec['id']}/{role}: execution commit")
                exit_code = block.get("workers", {}).get(role, {}).get("exit_code")
                audit.require(exit_code == 0, f"{spec['id']}/{role}: recorded process exit code")
                workers.append({"block_id": spec["id"], "pair": spec["pair"], "condition": spec["condition"],
                                "worker_role": role, **{key: worker.get(key) for key in (
                                    "checkpoint_id", "physical_gpu", "pid", "status", "loading_seconds", "shutdown_seconds",
                                    "elapsed_seconds", "native_api_seconds", "outer_request_seconds", "warmup_generations",
                                    "foreground_generations", "background_generations", "peak_cuda_bytes", "runtime")}})
        fg = [row for row in gathered.get("foreground", []) if row.get("phase") == "foreground"]
        if (len(fg) == 64 and all(positive(row.get(timer)) for row in fg for timer in TIMERS)
                and markers.get("foreground", {}).get("END") is not None):
            entry = {"block_id": spec["id"], "checkpoint_id": spec["checkpoint"], "pair": spec["pair"], "condition": spec["condition"],
                     "requests": len(fg), **{timer: sum(row[timer] for row in fg) for timer in TIMERS},
                     **{field: sum(row[field] for row in fg) for field in COUNTS},
                     "foreground_observed_outer_envelope_seconds": max(row["outer_end"] for row in fg) - min(row["outer_start"] for row in fg),
                     "foreground_completion_envelope_seconds": markers["foreground"]["END"]["monotonic"] - min(row["outer_start"] for row in fg)}
            entry["foreground_completed_requests_per_second"] = len(fg) / entry["foreground_completion_envelope_seconds"]
            blocks.append(entry)
            if spec["condition"] == "busy":
                bg = [row for row in gathered.get("background", []) if row["phase"] == "background"]
                try:
                    measured = overlap(fg, bg)
                    audit.require(measured["all_foreground_native_intervals_inside_background_envelope"], f"{spec['id']}: sustained background API envelope")
                    for key, value in measured.items():
                        actual = block.get("overlap", {}).get(key)
                        audit.require(same_measurement(actual, value), f"{spec['id']}: recomputed overlap {key}")
                    fg_start, fg_end = min(row["outer_start"] for row in fg), max(row["outer_end"] for row in fg)
                    bg_start, bg_end = min(row["outer_start"] for row in bg), max(row["outer_end"] for row in bg)
                    active, end = markers["background"]["ACTIVE"]["monotonic"], markers["background"]["END"]["monotonic"]
                    foreground_completed = markers["foreground"]["END"]["monotonic"]
                    stop = markers["background"]["STOP"]["monotonic"]
                    audit.require(active <= fg_start <= fg_end <= foreground_completed <= stop <= end, f"{spec['id']}: active phase and stop coverage")
                    audit.require(measured["background_native_envelope"][1] >= foreground_completed, f"{spec['id']}: native background through complete foreground phase")
                    audit.require(all(markers[role]["READY"]["monotonic"] <= fg_start for role in roles), f"{spec['id']}: both initializations/warmups precede scoring")
                    combined_envelope = max(foreground_completed, end) - min(fg_start, bg_start)
                    overlaps.append({"block_id": spec["id"], **measured,
                                     "foreground_outer_envelope": [fg_start, fg_end], "background_outer_envelope": [bg_start, bg_end],
                                     "background_active_phase": [active, end], "active_phase_covers_foreground_outer": active <= fg_start <= fg_end <= end,
                                     "active_phase_coverage_fraction": max(0, min(end, fg_end) - max(active, fg_start)) / (fg_end - fg_start),
                                     "completed_phase_envelope": [min(fg_start, bg_start), max(foreground_completed, end)],
                                     "foreground_phase_end": foreground_completed, "background_phase_end": end,
                                     "combined_completion_envelope_seconds": combined_envelope,
                                     "observed_completed_requests": len(fg) + len(bg),
                                     "observed_completed_requests_per_second": (len(fg) + len(bg)) / combined_envelope,
                                     "foreground_completed_requests_per_second": len(fg) / (foreground_completed - fg_start),
                                     "background_completed_requests_per_second": len(bg) / (end - bg_start)})
                except (KeyError, TypeError, ValueError) as error:
                    audit.require(False, f"{spec['id']}: missing/malformed overlap evidence: {error}")
    counts = Counter(row.get("phase", "unknown") for row in all_rows)
    audit.require(counts["foreground"] == 1024 and counts["warmup"] == 48 and 0 < counts["background"] <= 1024, "Overall 1024 scored / 48 warmup / <=1024 actual background counts")
    audit.require(len(workers) == 24 and len(blocks) == 16 and len(overlaps) == 8, "Complete worker/block/busy coverage")
    runtime_fields = ("backend", "capture_backend", "sglang_version", "sglang_kernel_version", "torch_version",
                      "transformers_version", "engine_source_file", "memory_fraction", "max_total_tokens",
                      "draft_block_size", "target_attention_backend", "draft_attention_backend", "cuda_graph_max_batch_size")
    if workers:
        stable_runtime = {name: (workers[0].get("runtime") or {}).get(name) for name in runtime_fields}
        for worker in workers:
            audit.require({name: (worker.get("runtime") or {}).get(name) for name in runtime_fields} == stable_runtime,
                          f"{worker['block_id']}/{worker['worker_role']}: common runtime versions/settings")
    telemetry_path = root / "telemetry.jsonl"
    telemetry = []
    try:
        raw = telemetry_path.read_bytes()
        audit.manifest[str(telemetry_path)] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        telemetry = [json.loads(line) for line in raw.splitlines() if line.strip()]
        isolation_path = root / "isolation_checks.jsonl"
        isolation_raw = isolation_path.read_bytes()
        audit.manifest[str(isolation_path)] = {"sha256": hashlib.sha256(isolation_raw).hexdigest(), "bytes": len(isolation_raw)}
        isolation = [json.loads(line) for line in isolation_raw.splitlines() if line.strip()]
        by_time = {row["telemetry_monotonic"]: row for row in isolation}
        audit.require(len(isolation) == len(telemetry) == len(by_time), "One ownership audit per resource sample")
        audit.require(bool(telemetry), "Resource telemetry missing")
        for index, sample in enumerate(telemetry):
            audit.require(sample["free_bytes"] >= plan["storage_reserve_bytes"], f"Telemetry {index}: reserve")
            audit.require({gpu["uuid"] for gpu in sample["gpus"]} == {plan["foreground_gpu"], plan["background_gpu"]}, f"Telemetry {index}: GPU identities")
            allowed = set(sample.get("allowed_worker_process_groups", []))
            expected_workers = controller_blocks.get(sample.get("block"), {}).get("workers", {})
            gpu_by_group = {worker["pid"]: plan[f"{role}_gpu"] for role, worker in expected_workers.items()}
            audit.require(allowed <= set(gpu_by_group), f"Telemetry {index}: allowed groups are owned by current block")
            checked = by_time.get(sample["monotonic"], {})
            audit.require(checked.get("passed") is True, f"Telemetry {index}: isolation audit passed")
            owned = checked.get("owned_gpu_jobs", [])
            audit.require({(int(row["pid"]), row["gpu_uuid"]) for row in sample["jobs"]} == {(row["pid"], row["gpu_uuid"]) for row in owned}, f"Telemetry {index}: ownership covers every sampled GPU job")
            for job in owned:
                audit.require(job["process_group"] in allowed and job["gpu_uuid"] == gpu_by_group.get(job["process_group"]), f"Telemetry {index}: job ownership and GPU assignment")
            if not allowed:
                audit.require(not sample["jobs"], f"Telemetry {index}: idle admission has compute jobs")
        audit.require(telemetry[0]["free_bytes"] >= plan["storage_reserve_bytes"] + plan["peak_write_bytes"], "Initial peak-storage admission")
        audit.require(not telemetry[0]["jobs"] and not telemetry[-1]["jobs"], "Both-card initial/final idle samples")
        audit.require(set(row["block"] for row in telemetry if row.get("block")) == {row["id"] for row in plan["schedule"]}, "Telemetry covers every block")
        for spec in plan["schedule"]:
            samples = [row for row in telemetry if row.get("block") == spec["id"]]
            audit.require(bool(samples) and samples[0]["free_bytes"] >= plan["storage_reserve_bytes"] + plan["peak_write_bytes"], f"{spec['id']}: peak storage budget at block admission")
            fg = [row for row in all_rows if row.get("block_id") == spec["id"] and row.get("phase") == "foreground" and row.get("native_interval")]
            if fg:
                start = min(row["native_interval"]["start"] for row in fg)
                end = max(row["native_interval"]["end"] for row in fg)
                active_samples = [row for row in samples if start <= row["monotonic"] <= end]
                expected_gpus = {plan["foreground_gpu"], plan["background_gpu"]} if spec["condition"] == "busy" else {plan["foreground_gpu"]}
                audit.require(bool(active_samples) and all({job["gpu_uuid"] for job in row["jobs"]} == expected_gpus for row in active_samples), f"{spec['id']}: observed GPU process coverage during scoring")
    except (OSError, KeyError, TypeError, ValueError) as error:
        audit.require(False, f"Resource evidence unreadable: {error}")
    audit.require(positive(receipt.get("elapsed_seconds")) and receipt["elapsed_seconds"] <= plan["timeout_seconds"] + 30, "Controller original time budget")
    # Make all raw timings available, including background and warmups; no deletion
    # or correction happens here. Raw token/trace originals remain in input root.
    compact_fields = ("block_id", "pair", "condition", "checkpoint_id", "worker_role", "phase", "observation_index",
                      "panel_ordinal", "record_id", *TIMERS, *COUNTS, "finish_reason", "outer_start", "outer_end", "native_interval", "status", "valid", "error", "raw_local_path")
    compact = [{key: row.get(key) for key in compact_fields} for row in all_rows]
    csv_write(output / "ALL_GENERATIONS.csv", compact)
    csv_write(output / "FOREGROUND_TIMINGS.csv", [row for row in compact if row["phase"] == "foreground"])
    csv_write(output / "BACKGROUND_INTERVALS.csv", [row for row in compact if row["phase"] == "background"])
    csv_write(output / "BLOCK_TOTALS.csv", blocks)
    csv_write(output / "WORKER_COSTS.csv", workers)
    csv_write(output / "OVERLAP.csv", overlaps)
    csv_write(output / "RESOURCE_SAMPLES.csv", telemetry)
    grouped = defaultdict(list)
    for row in all_rows:
        if row.get("phase") == "foreground" and "record_id" in row:
            grouped[row["checkpoint_id"], row["condition"], row["record_id"]].append(row)
    means = []
    for (arm, condition, record), rows in grouped.items():
        audit.require(len(rows) == 4 and {row["pair"] for row in rows} == {1, 2, 3, 4}, f"{arm}/{condition}/{record}: four repeats")
        means.append({"checkpoint_id": arm, "condition": condition, "record_id": record, "repeats": len(rows),
                      **{timer: statistics.mean(row[timer] for row in rows) if all(positive(row.get(timer)) for row in rows) else None for timer in TIMERS},
                      **{field: rows[0].get(field) for field in COUNTS}})
    csv_write(output / "REQUEST_MEANS.csv", means)
    passed = not audit.errors
    calculated = {timer: effects(blocks, timer) for timer in TIMERS} if passed else {}
    primary = calculated.get("native_generation_seconds")
    contrasts = []
    for timer, calculation in calculated.items():
        for arm, row in calculation["arms"].items():
            contrasts.extend({"timer": timer, "contrast": arm + "_busy_over_idle", "pair": pair, "log_ratio": value,
                              "ratio": math.exp(value)} for pair, value in enumerate(row["paired_log_interval"]["paired_log_values"], 1))
        contrasts.extend({"timer": timer, "contrast": "interaction", "pair": pair, "log_ratio": value, "ratio": math.exp(value)}
                         for pair, value in enumerate(calculation["interaction"]["paired_log_interval"]["paired_log_values"], 1))
    csv_write(output / "PAIRED_CONTRASTS.csv", contrasts)
    cross_arm = [{"record_id": row["record_id"], "different_fields": [name for name in ("response_ids", "finish_reason", *COUNTS)
                                                                 if references["A0E12"][row["record_id"]][name] != references["A3E12"][row["record_id"]][name]]} for row in panel]
    cross_arm = [row for row in cross_arm if row["different_fields"]]
    output_differences = [row for row in cross_arm if set(row["different_fields"]) & {"response_ids", "finish_reason"}]
    count_differences = [row for row in cross_arm if set(row["different_fields"]) & set(COUNTS)]
    gpu_memory = {}
    for gpu_uuid in (plan["foreground_gpu"], plan["background_gpu"]):
        values = []
        for sample in telemetry:
            for gpu in sample.get("gpus", []):
                if gpu.get("uuid") == gpu_uuid:
                    try:
                        value = float(gpu["memory.used"])
                        if math.isfinite(value) and value >= 0:
                            values.append(value)
                    except (KeyError, ValueError, TypeError):
                        pass
        gpu_memory[gpu_uuid] = {"observed_peak_memory_used_mib": max(values, default=None), "samples_with_memory": len(values)}
    summary = {"verification_status": "ANALYZED", "raw_audit_passed": passed,
               "execution_commit": receipt.get("execution_commit"), "plan_sha256": digest(root / "plan.json"),
               "raw_root": str(root), "counts": dict(counts), "workers": len(workers), "blocks": len(blocks),
               "completion_counts": {"attempted_rows": len(all_rows), "with_completed_output": sum("response_ids" in row for row in all_rows),
                                     "valid": sum(row.get("valid") is True for row in all_rows),
                                     "invalid_or_unknown": sum(row.get("valid") is not True for row in all_rows)},
               "effects": calculated, "overlap": overlaps, "cross_checkpoint_differences": cross_arm,
               "cross_checkpoint_output_differences": output_differences, "cross_checkpoint_count_differences": count_differences,
               "costs": {"controller_elapsed_seconds": receipt.get("elapsed_seconds"),
                         "worker_lifetime_sum_seconds": known_sum(row["elapsed_seconds"] for row in workers),
                         "worker_loading_sum_seconds": known_sum(row["loading_seconds"] for row in workers),
                         "worker_shutdown_sum_seconds": known_sum(row["shutdown_seconds"] for row in workers),
                         "native_seconds_by_phase": {phase: known_sum(row.get("native_generation_seconds") for row in all_rows if row.get("phase", "unknown") == phase) for phase in counts},
                         "evaluator_seconds_by_phase": {phase: known_sum(row.get("evaluation_request_seconds") for row in all_rows if row.get("phase", "unknown") == phase) for phase in counts},
                         "warning": "Nested timers and concurrent worker lifetimes are not additive GPU occupancy or deployment throughput."},
               "resources": {"samples": len(telemetry), "minimum_free_bytes": min((row["free_bytes"] for row in telemetry), default=None),
                             "final_free_bytes": receipt.get("free_bytes_after"), "gpu_memory": gpu_memory,
                             "memory_interpretation": "Sampled used-memory peaks are descriptive; they neither give exact unsampled peaks/free capacity nor diagnose a latency cause."},
               "fallacy_scan_coverage": "11/11", "fallacy_scan": fallacy_scan(primary),
               "inference_limits": ["Four sequential paired rounds; independent Gaussian log contrasts are weakly testable and temporal drift/carryover remain possible.",
                                    "Ratio-of-sums point estimate and geometric-mean log-t interval target different weighting; the interval is not an exact CI for the ratio of sums.",
                                    "Unadjusted intervals, not simultaneous coverage; no null result proves equivalence.",
                                    "Fixed reused development panel, selected checkpoints, one hardware orientation and native evaluation load; no training or other-model generalization.",
                                    "Draft checkpoint file hashes before/after plus raw trajectory identity do not independently digest loaded in-memory tensors or reexecute the target verifier; target configuration/EOS hashes do not hash all target weights.",
                                    "API wall intervals include synchronous waits, not kernel-only GPU time. No manual time corrections or automatic future scheduling-policy adoption."]}
    write_json(output / "SUMMARY.json", summary)
    write_json(output / "AUDIT.json", {"passed": passed, "checks": audit.checks, "errors": audit.errors, "warnings": audit.warnings,
                                       "raw_files_read": len(audit.manifest), "bulk_artifacts_rehashed_now": rehash_bound_files})
    write_json(output / "IDENTITIES.json", {"plan": plan, "initial_artifact_checks": receipt.get("initial_artifact_checks"),
                                           "final_artifact_checks": receipt.get("final_artifact_checks"), "analysis_source_sha256": digest(__file__)})
    write_json(output / "RAW_MANIFEST.json", audit.manifest)
    (output / "REPORT.md").write_text(render_report(summary, audit))
    return passed


def render_report(summary, audit):
    lines = ["# Cross-GPU native evaluation interference", "", "## Material Passport", "",
             "- Mode: experiment-agent validate; Verification Status: ANALYZED (CPU raw-evidence audit, not an independent model rerun).",
             "- Scope: bounded GPU0 native evaluation with GPU1 idle or running A0E12 native evaluation; Stage 1/project None unchanged.",
             f"- Execution commit: `{summary['execution_commit']}`; plan SHA256: `{summary['plan_sha256']}`.",
             f"- Raw source: `{summary['raw_root']}`. All original timings, output tokens and traces remain there; RAW_MANIFEST.json authenticates files read.", "",
             f"Raw audit: **{'PASS' if summary['raw_audit_passed'] else 'FAIL'}**, {audit.checks} checks; {len(audit.errors)} errors.",
             f"Attempted observation rows by phase: {summary['counts']}; completion audit: {summary['completion_counts']}; workers: {summary['workers']}; complete foreground blocks: {summary['blocks']}.", ""]
    if not summary["raw_audit_passed"]:
        lines.extend(["Primary effects withheld: complete valid coverage and resource/identity evidence are required. Raw measured rows remain in CSV files.", "", *[f"- {error}" for error in audit.errors], ""])
    else:
        lines.extend(["## Timing contrasts", "", "Positive busy/idle change means slower foreground evaluation with GPU1 busy. All four within-round contrasts are in PAIRED_CONTRASTS.csv.", "",
                      "| Timer | Checkpoint | Idle sum (s) | Busy sum (s) | Ratio-of-sums change | Geometric change | Model-based 95% interval |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        for timer, result in summary["effects"].items():
            for arm, value in result["arms"].items():
                interval = value["paired_log_interval"]
                lo, hi = interval["change_percent_ci95"]
                lines.append(f"| {timer} | {arm} | {value['idle_sum_seconds']:.6f} | {value['busy_sum_seconds']:.6f} | {value['change_percent']:+.4f}% | {100 * (interval['geometric_ratio'] - 1):+.4f}% | [{lo:+.4f}, {hi:+.4f}]% |")
        primary = summary["effects"]["native_generation_seconds"]
        interaction = primary["interaction"]
        lo, hi = interaction["paired_log_interval"]["change_percent_ci95"]
        ratios = interaction["condition_A3_over_A0_ratio_of_sums"]
        lines.extend(["", f"A3/A0 native ratio: idle **{ratios['idle']:.8f}**, busy **{ratios['busy']:.8f}**. The ratio-of-ratios distortion is **{interaction['ratio_distortion_percent']:+.4f}%**; the four-pair geometric interaction interval is **[{lo:+.4f}, {hi:+.4f}]%**.",
                      interaction["interpretation"], "",
                      "| Round | A0 busy/idle | A3 busy/idle | Interaction log contrast | Interaction ratio change |",
                      "|---|---:|---:|---:|---:|"])
        for index, contrast in enumerate(interaction["paired_log_interval"]["paired_log_values"]):
            lines.append(f"| {index + 1} | {primary['arms']['A0E12']['within_pair_ratios'][index]:.8f} | {primary['arms']['A3E12']['within_pair_ratios'][index]:.8f} | {contrast:+.8f} | {100 * math.expm1(contrast):+.4f}% |")
        lines.extend(["",
                      "The ±0.5% discussion margin was specified before measurement. This is not an equivalence test or an automatic scheduling decision. No assumed contention percentage is subtracted from any time.", "",
                      "Intervals use mean(log busy/idle) ± t(0.975,3) × SD(log ratios)/√4, with t=3.182446305284263. They describe a geometric mean across four rounds; the primary ratio-of-sums uses different weights. The interval is therefore not claimed as an exact confidence interval for that primary point estimate. Independence and Gaussian log-contrast assumptions are weakly testable with four sequential rounds; balanced fixed order does not eliminate drift or carryover.", "",
                      "## Actual overlap and completed workload", "", "| Block | Background completions | Native API overlap | Active-phase coverage | Combined envelope (s) | Actual completions / envelope (s⁻¹) |", "|---|---:|---:|---:|---:|---:|"])
        for row in summary["overlap"]:
            lines.append(f"| {row['block_id']} | {row['background_requests']} | {100 * row['native_api_overlap_fraction']:.3f}% | {100 * row['active_phase_coverage_fraction']:.3f}% | {row['combined_completion_envelope_seconds']:.6f} | {row['observed_completed_requests_per_second']:.6f} |")
        lines.extend(["", "Completion rates use actual foreground plus background completions from the first observed request start through the last worker END marker, including natural gaps and final evaluator validation/output work. They exclude engine startup, warmup and shutdown. They are observed request mix rates, not assumed doubling or steady-state deployment throughput. Background request count depends on when foreground completes. The active phase is coordination evidence, not continuous kernel activity. Per-request API intervals and all background raw timings are retained in BACKGROUND_INTERVALS.csv.", ""])
    costs = summary["costs"]
    lines.extend(["## Cost, identity and scope", "", f"Controller elapsed: {costs['controller_elapsed_seconds']} s. Summed worker lifetimes: {costs['worker_lifetime_sum_seconds']:.6f} s; loading: {costs['worker_loading_sum_seconds']:.6f} s; shutdown: {costs['worker_shutdown_sum_seconds']:.6f} s. These overlapping/nested quantities must not be added together as total GPU time.", "",
                  "Native generation is synchronous API wall time, excluding surrounding trace retrieval and file work. Observed request time begins before the initial observation write and ends when the underlying generator returns. Evaluator request time additionally includes the observer's native/reference checks and remaining observation writes, but excludes the evaluator's own subsequent output write/reporting. Controller/worker clocks account separately for loading, warmups, gaps and shutdown. None is kernel-only time or a proven instrumentation-free latency.", "",
                  "Own-checkpoint tokens, termination and all verification/acceptance counts are compared against retained references across both conditions and all four rounds, including warmups/background. Original engine outputs, saved native blocks and ordinary evaluator records are crosschecked. Source and draft-checkpoint file identities are sealed before/after execution; target configuration/EOS identities are bound, but target weight binaries and loaded tensors are not independently digested. This is not a fresh target-only proof of losslessness.", "",
                  f"Cross-checkpoint token-sequence or termination differences affect **{len(summary['cross_checkpoint_output_differences'])}/64** panel identities. Output-token/verification-call/accepted-token/progress count differences affect **{len(summary['cross_checkpoint_count_differences'])}/64** identities; the groups can overlap. Different verification/acceptance counts do not imply different output tokens. All requests remain in the fixed-panel comparisons; details are in SUMMARY.json.", "",
                  "FOREGROUND_TIMINGS.csv retains all scored request timings; ALL_GENERATIONS.csv also includes every warmup/background timing; BLOCK_TOTALS.csv and REQUEST_MEANS.csv preserve block totals and four-repeat request means. WORKER_COSTS.csv, RESOURCE_SAMPLES.csv, OVERLAP.csv and IDENTITIES.json retain resource, timing and provenance evidence.", "",
                  f"Resource telemetry: {summary['resources']['samples']} samples; minimum free disk {summary['resources']['minimum_free_bytes']} bytes; final free disk {summary['resources']['final_free_bytes']} bytes.", "",
                  "| Physical GPU | Observed peak used memory (MiB) | Samples with memory |", "|---|---:|---:|"])
    for uuid, values in summary["resources"]["gpu_memory"].items():
        lines.append(f"| {uuid} | {values['observed_peak_memory_used_mib']} | {values['samples_with_memory']} |")
    lines.extend(["", summary["resources"]["memory_interpretation"], "",
                  "## Limits and statistical fallacy scan", "", *[f"- {limit}" for limit in summary["inference_limits"]], "",
                  "Coverage: **11/11 checked**. Confidence: CAUTION. No null result establishes equivalence, and no result changes the research stage or future scheduling policy.", ""])
    lines.extend(f"{item['id']}. **{item['name']}:** {item['assessment']}" for item in summary["fallacy_scan"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    parser.add_argument("--rehash-bound-files", action="store_true")
    args = parser.parse_args()
    mappings = [tuple(value.split("=", 1)) for value in args.path_map]
    if any(len(value) != 2 for value in mappings):
        parser.error("Each path map must have OLD=NEW form")
    passed = analyze(args.input, args.output, mappings, args.rehash_bound_files)
    print(json.dumps({"raw_audit_passed": passed, "report": str(args.output / "REPORT.md")}))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
