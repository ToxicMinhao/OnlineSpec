"""CPU-only summaries of the fixed E0--E58 development curve and repeat panel.

Selection is descriptive and is sealed only after the full curve is complete.
Outputs are allowed to differ; native execution validity and input identity are
checked independently of token agreement. No training or serving runs here.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np


FINAL_EVENT = 58
PANEL_SIZE = 256
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261205
PLATEAU_RULE = {
    "candidate_events": [1, 49], "window_points": 5, "max_initial_range_ratio": 1.01,
    "later_rolling_median_ratio_bounds": [1 / 1.01, 1.01],
    "last_rolling_window_start": 54,
    "selection": "earliest qualifying event after all E0--E58 measurements",
    "interpretation": "descriptive sustained-plateau heuristic, not a convergence proof or early-stop rule",
}
MEASURES = ("native_generation_seconds", "request_seconds", "verification_calls",
            "accepted_draft_tokens", "output_tokens", "committed_progress")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_path(value, base):
    path = Path(value)
    return path if path.is_absolute() else Path(base) / path


def positive(value, name):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def select_plateau(points):
    """Apply the prespecified rule once to a complete, ordered 59-point curve."""
    if [point["event"] for point in points] != list(range(FINAL_EVENT + 1)):
        raise ValueError("Plateau selection requires exactly E0--E58 in event order")
    times = [positive(point["native_generation_seconds"], "native time") for point in points]
    candidates = []
    selected = None
    for event in range(1, 50):
        first = times[event:event + 5]
        center = median(first)
        later = [{"start_event": start, "median_seconds": median(times[start:start + 5])}
                 for start in range(event + 1, 55)]
        unstable = [row["start_event"] for row in later
                    if not center / 1.01 <= row["median_seconds"] <= center * 1.01]
        qualifies = max(first) / min(first) <= 1.01 and not unstable
        candidates.append({"event": event, "initial_median_seconds": center,
                           "initial_range_ratio": max(first) / min(first),
                           "later_rolling_medians": later, "violating_window_starts": unstable,
                           "qualifies": qualifies})
        if qualifies and selected is None:
            selected = event
    return {"status": "selected" if selected is not None else "no_plateau",
            "plateau_event": selected, "rule": PLATEAU_RULE, "candidates": candidates}


def load_evaluation(result_path, *, panel_size=PANEL_SIZE):
    """Rebuild one activation from raw outputs; do not require output equality."""
    result_path = Path(result_path)
    result = read_json(result_path)
    if result.get("status") != "completed" or not result.get("metrics_valid"):
        raise ValueError(f"Incomplete/invalid evaluation: {result_path}")
    records = read_json(resolve_path(result["records_path"], result_path.parent))
    if len(records) != panel_size or result["planned_executions"] != panel_size:
        raise ValueError(f"Expected {panel_size} once-per-request records: {result_path}")
    rows, seen = [], set()
    for ordinal, record in enumerate(records):
        raw_path = resolve_path(record["raw_path"], result_path.parent)
        raw = read_json(raw_path)
        identity = record["record_id"]
        if identity in seen or record["request_ordinal"] != ordinal or record["repeat"] != 1:
            raise ValueError(f"Duplicate identity or incorrect request/repeat order: {raw_path}")
        seen.add(identity)
        if not record.get("valid") or record.get("validation_errors"):
            raise ValueError(f"Invalid native execution: {raw_path}")
        if raw["checkpoint"] != result["checkpoint"]:
            raise ValueError(f"Checkpoint identity differs: {raw_path}")
        for field in ("record_id", "request_ordinal", "repeat", "finish_reason", *MEASURES):
            if raw[field] != record[field]:
                raise ValueError(f"Raw/record {field} differs: {raw_path}")
        native = positive(raw["native_generation_seconds"], "native time")
        outer = positive(raw["request_seconds"], "outer request time")
        if outer < native:
            raise ValueError(f"Outer/native timer boundaries disagree: {raw_path}")
        if (raw["output_tokens"] != len(raw["response_ids"])
                or raw["verification_calls"] != len(raw["trace"])
                or raw["accepted_draft_tokens"] != sum(block["accepted_draft_tokens"] for block in raw["trace"])
                or raw["committed_progress"] != sum(block["committed_progress"] for block in raw["trace"])):
            raise ValueError(f"Raw counts disagree with output/trace: {raw_path}")
        if any(not isinstance(raw[name], int) or isinstance(raw[name], bool) or raw[name] < 0
               for name in MEASURES[2:]):
            raise ValueError(f"Invalid native counts: {raw_path}")
        rows.append({**raw, "raw_path": str(raw_path)})
    totals = {name: sum(row[name] for row in rows) for name in MEASURES}
    calls = totals["verification_calls"]
    totals["accepted_draft_tokens_per_call"] = totals["accepted_draft_tokens"] / calls if calls else None
    totals["requests"] = len(rows)
    return result, rows, totals


def output_comparison(actual, reference):
    """Descriptive differences only; neither equality nor equal length is a gate."""
    left, right = actual["response_ids"], reference["response_ids"]
    different = sum(a != b for a, b in zip(left, right)) + abs(len(left) - len(right))
    return {"tokens_differ": left != right, "termination_differs": actual["finish_reason"] != reference["finish_reason"],
            "output_length_difference": len(left) - len(right), "differing_token_positions": different}


def paired_bootstrap(first, second, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Ratio of paired request totals; repeats must be averaged before this call."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if (first.ndim != 1 or first.size == 0 or first.shape != second.shape
            or not np.all(np.isfinite(first)) or not np.all(np.isfinite(second))
            or np.any(first <= 0) or np.any(second <= 0) or draws < 1):
        raise ValueError("Bootstrap requires equally sized positive finite paired request times")
    rng = np.random.default_rng(seed)
    ratios = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 512):
        count = min(512, draws - start)
        indices = rng.integers(0, len(first), size=(count, len(first)))
        ratios[start:start + count] = first[indices].sum(axis=1) / second[indices].sum(axis=1)
    reduction = 100 * (1 - 1 / ratios)
    point = float(first.sum() / second.sum())
    return {"first_over_second_time_ratio": point,
            "time_ratio_95_percent_interval": np.quantile(ratios, [.025, .975]).tolist(),
            "second_time_reduction_percent": 100 * (1 - 1 / point),
            "time_reduction_percent_95_percent_interval": np.quantile(reduction, [.025, .975]).tolist(),
            "draws": draws, "seed": seed, "unit": "paired request after averaging four actual repeats",
            "scope": "conditional on this fixed development panel and trained checkpoints; unadjusted, no training-seed or selection uncertainty"}


def summarize_remeasurement(manifest_path, *, panel_size=PANEL_SIZE):
    manifest_path = Path(manifest_path)
    manifest = read_json(manifest_path)
    if manifest["status"] != "completed":
        return {"status": manifest["status"], "manifest_path": str(manifest_path)}
    activations = manifest["activations"]
    expected = [(1, "A"), (1, "B"), (2, "B"), (2, "A"),
                (3, "A"), (3, "B"), (4, "B"), (4, "A")]
    if [(item["pair"], item["arm"]) for item in activations] != expected:
        raise ValueError("Remeasurement must retain exactly AB, BA, AB, BA")
    gathered = {"A": {}, "B": {}}
    costs, panel, prompts, raw_paths = [], None, {}, set()
    pair_orders = {}
    for item in activations:
        path = resolve_path(item["evaluation_path"], manifest_path.parent)
        result, rows, totals = load_evaluation(path, panel_size=panel_size)
        if result["checkpoint"] != item["checkpoint"]:
            raise ValueError("Remeasurement checkpoint binding differs")
        ids = [row["record_id"] for row in rows]
        if panel is None:
            panel = set(ids)
        if set(ids) != panel:
            raise ValueError("Remeasurement panel identities differ")
        pair_orders.setdefault(item["pair"], ids)
        if pair_orders[item["pair"]] != ids:
            raise ValueError("Paired activations must use identical request order")
        for row in rows:
            identity = row["record_id"]
            prompts.setdefault(identity, row["prompt_ids"])
            if prompts[identity] != row["prompt_ids"]:
                raise ValueError("Remeasurement exact prompt IDs differ")
            if row["raw_path"] in raw_paths:
                raise ValueError("Remeasurement reused a raw execution")
            raw_paths.add(row["raw_path"])
            # Keep only compact per-request evidence across activations; native
            # traces remain on disk and only the current activation is in RAM.
            compact = {key: value for key, value in row.items() if key not in ("trace", "prompt_ids")}
            gathered[item["arm"]].setdefault(identity, []).append({**compact, "pair": item["pair"]})
        costs.append({**item, **totals, "evaluation_elapsed_seconds": result["elapsed_seconds"]})
    request_means, arm_totals = [], {}
    for arm, requests in gathered.items():
        for identity in sorted(requests):
            repeated = sorted(requests[identity], key=lambda row: row["pair"])
            if [row["pair"] for row in repeated] != [1, 2, 3, 4]:
                raise ValueError("Every request must retain four distinct pair observations per checkpoint")
            means = {name: sum(row[name] for row in repeated) / 4 for name in MEASURES}
            differences = [output_comparison(row, repeated[0]) for row in repeated[1:]]
            request_means.append({"arm": arm, "record_id": identity, **means,
                                  "repeat_tokens_vary": any(row["tokens_differ"] for row in differences),
                                  "repeat_termination_varies": any(row["termination_differs"] for row in differences),
                                  "output_token_counts": [row["output_tokens"] for row in repeated],
                                  "verification_call_counts": [row["verification_calls"] for row in repeated]})
        totals = {name: sum(row[name] for row in request_means if row["arm"] == arm) for name in MEASURES}
        calls = totals["verification_calls"]
        arm_totals[arm] = {**totals, "accepted_draft_tokens_per_call": totals["accepted_draft_tokens"] / calls if calls else None}
    ids = sorted(panel)
    means = {(row["arm"], row["record_id"]): row for row in request_means}
    comparison = paired_bootstrap([means["A", identity]["native_generation_seconds"] for identity in ids],
                                  [means["B", identity]["native_generation_seconds"] for identity in ids])
    differences = []
    for identity in ids:
        for left, right in zip(sorted(gathered["A"][identity], key=lambda row: row["pair"]),
                               sorted(gathered["B"][identity], key=lambda row: row["pair"])):
            differences.append({"record_id": identity, "pair": left["pair"], **output_comparison(right, left)})
    return {"status": "completed", "manifest_path": str(manifest_path), "arm_totals": arm_totals,
            "comparison": comparison, "request_means": request_means, "activation_costs": costs,
            "paired_output_differences": differences,
            "paired_outputs_with_different_tokens": sum(row["tokens_differ"] for row in differences),
            "paired_outputs_with_different_termination": sum(row["termination_differs"] for row in differences),
            "within_checkpoint_requests_with_varying_outputs": sum(row["repeat_tokens_vary"] for row in request_means),
            "training_responses": 0, "optimizer_updates": 0, "timed_generations": 8 * panel_size}


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)


def plot_curve(points, output_dir, plateau_event=None):
    """Standard scientific plot; availability does not change selection or runs."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        return {"status": "unavailable", "reason": str(error)}
    figure, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    panels = [("native_generation_seconds", "Native serving time (s)"), ("speedup", "Speedup T0 / Tk"),
              ("verification_calls", "Verification calls"), ("accepted_draft_tokens_per_call", "Accepted draft tokens / call"),
              ("output_tokens", "Output tokens"), ("cumulative_training_responses", "Cumulative training / Adam")]
    for axis, (field, label) in zip(axes.flat, panels):
        axis.plot([point["event"] for point in points], [point[field] for point in points], ".-", label=field)
        if field == "cumulative_training_responses":
            axis.plot([point["event"] for point in points], [point["optimizer_updates"] for point in points],
                      "--", label="Adam updates (overlaps when equal)")
            axis.legend(fontsize=8)
        if plateau_event is not None:
            axis.axvline(plateau_event, linestyle=":", color="tab:red")
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
    for axis in axes[-1]:
        axis.set_xlabel("Update event (E0 = frozen draft)")
    figure.suptitle("CIOD fresh constant-LR development curve · fixed 256-request panel · one observation/event")
    figure.tight_layout()
    paths = []
    for extension in ("png", "pdf"):
        path = Path(output_dir) / f"curve.{extension}"
        figure.savefig(path, dpi=180)
        paths.append(str(path))
    plt.close(figure)
    return {"status": "completed", "paths": paths}


def collect_costs_and_checkpoints(root, points):
    """Read the completed-event audits; nested teacher time is never added twice."""
    costs, checkpoints = [], []
    for point in points:
        checkpoint = Path(point["checkpoint"])
        checkpoints.append({"event": point["event"], "checkpoint": str(checkpoint),
                            "directory_present": checkpoint.is_dir(),
                            "model_files": [str(path) for path in sorted(checkpoint.glob("*.safetensors"))],
                            "recovery_present": (checkpoint / "recovery.pt").is_file(),
                            "recovery_retirement_receipt": str(Path(root) / "retention" / f"recovery-E{point['event']:02d}.json")
                            if (Path(root) / "retention" / f"recovery-E{point['event']:02d}.json").is_file() else None})
        audit_path = resolve_path(point["training_audit_path"], root) if point.get("training_audit_path") else Path(root) / "audits" / f"E{point['event']:02d}.json"
        if not audit_path.exists():
            continue
        audit = read_json(audit_path)
        if audit["event"] != point["event"] or audit["checkpoint"] != point["checkpoint"]:
            raise ValueError("Event cost audit/checkpoint identity differs")
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
               for value in audit["costs"].values()):
            raise ValueError("Event cost audit contains invalid time")
        costs.append({"event": point["event"], "audit_path": str(audit_path), **audit["costs"],
                      "peak_training_cuda_bytes": audit["peak_training_cuda_bytes"]})
    totals = {name: sum(row[name] for row in costs) for name in costs[0]
              if name.endswith("seconds") or name.endswith("seconds_nested")} if costs else {}
    return {"events": costs, "totals": totals,
            "scope": "Times retain their native event boundaries; teacher preparation is nested in feedback preparation. Do not sum overlapping phase timers into wall time."}, checkpoints


def analyze_curve(root, *, require_complete=False, verify_raw=True, make_plot=True):
    """Write an incremental report; seal selection only for the complete curve."""
    root = Path(root)
    curve_path = root / "curve.json"
    curve = read_json(curve_path)
    points = curve["points"] if isinstance(curve, dict) else curve
    if not points or [point["event"] for point in points] != list(range(len(points))) or len(points) > 59:
        raise ValueError("Curve must contain a contiguous E0-based prefix through at most E58")
    complete = len(points) == 59
    if require_complete and not complete:
        raise ValueError("Final analysis requires all E0--E58 measurements")
    rebuilt, reference_rows, prompt_ids, differences = [], {}, {}, []
    for point in points:
        point = dict(point)
        if verify_raw:
            result, rows, totals = load_evaluation(resolve_path(point["evaluation_path"], root))
            if result["checkpoint"] != point["checkpoint"]:
                raise ValueError("Curve/evaluation checkpoint identity differs")
            if point["event"] == 0:
                reference_rows = {row["record_id"]: row for row in rows}
                prompt_ids = {row["record_id"]: row["prompt_ids"] for row in rows}
            if ({row["record_id"] for row in rows} != set(reference_rows)
                    or any(row["prompt_ids"] != prompt_ids[row["record_id"]] for row in rows)):
                raise ValueError("Curve exact development-panel inputs differ")
            for name, value in totals.items():
                if name in point and isinstance(value, (int, float)) and not math.isclose(point[name], value, rel_tol=1e-10, abs_tol=1e-9):
                    raise ValueError(f"Curve aggregate {name} differs from raw records")
            point.update(totals)
            observations = [{"event": point["event"], "record_id": row["record_id"],
                             **output_comparison(row, reference_rows[row["record_id"]])} for row in rows]
            differences.extend(observations)
            point["outputs_differing_from_E0"] = sum(row["tokens_differ"] for row in observations)
            point["terminations_differing_from_E0"] = sum(row["termination_differs"] for row in observations)
        positive(point["native_generation_seconds"], "curve native time")
        point["speedup"] = points[0]["native_generation_seconds"] / point["native_generation_seconds"]
        rebuilt.append(point)
    selection = select_plateau(rebuilt) if complete else {"status": "pending_complete_curve", "plateau_event": None, "rule": PLATEAU_RULE}
    output_dir = root / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    selection_payload = {**selection, "curve_sha256": sha256(curve_path), "raw_verified": verify_raw}
    if complete and verify_raw:
        selection_path = output_dir / "selection.json"
        if selection_path.exists() and read_json(selection_path) != selection_payload:
            raise ValueError("A previously sealed selection differs; preserve it and diagnose the changed evidence")
        if not selection_path.exists():
            write_json(selection_path, selection_payload)
    repeated_path = root / "remeasurement" / "manifest.json"
    repeated = summarize_remeasurement(repeated_path) if repeated_path.exists() else {"status": "not_started"}
    costs, checkpoints = collect_costs_and_checkpoints(root, rebuilt)
    summary = {"status": "completed_curve" if complete else "partial_curve", "points": rebuilt,
               "curve_sha256": sha256(curve_path), "raw_verified": verify_raw,
               "selection": selection, "remeasurement": repeated,
               "event_costs": costs, "checkpoint_locations": checkpoints,
               "interpretation": "Development selection on one training trajectory; the E0 time reference is one observation, not target-only decoding."}
    if make_plot:
        summary["plot"] = plot_curve(rebuilt, output_dir, selection["plateau_event"])
    write_json(output_dir / "curve_summary.json", summary)
    write_csv(output_dir / "curve.csv", rebuilt)
    write_csv(output_dir / "event_costs.csv", costs["events"])
    write_csv(output_dir / "checkpoint_locations.csv", checkpoints)
    if differences:
        write_json(output_dir / "output_differences_from_E0.json", differences)
    if repeated.get("status") == "completed":
        write_csv(output_dir / "remeasurement_requests.csv", repeated["request_means"])
        write_csv(output_dir / "remeasurement_activations.csv", repeated["activation_costs"])
    lines = ["# CIOD full-curve report", "", "## Material Passport", "",
             "- Mode: experiment / CPU analysis; no research-stage transition.",
             f"- Source: `{curve_path}`; SHA-256 `{summary['curve_sha256']}`.",
             f"- Coverage: E0--E{rebuilt[-1]['event']}; raw verification: {verify_raw}.", "",
             "## Measurement", "",
             "Fresh CIOD, constant LR 1.5e-4, original alignment; fixed 256-request development panel. "
             "Native synchronous generation time excludes checkpoint loading and surrounding trace/IPC/file work. "
             "Outer request time is reported separately. Speedup is T0/Tk against the frozen draft, not target-only decoding. "
             "Outputs may differ in tokens, length or termination; these are descriptive measurements, not identical-output workload claims.", "",
             "| Event | Native s | Outer s | Calls | Accepted/call | Output tokens | Training responses | Adam updates | T0/Tk |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for point in rebuilt:
        accepted = point["accepted_draft_tokens_per_call"]
        accepted_text = f"{accepted:.6f}" if accepted is not None else "undefined (zero calls)"
        lines.append(f"| {point['event']} | {point['native_generation_seconds']:.6f} | {point['request_seconds']:.6f} | "
                     f"{point['verification_calls']:g} | {accepted_text} | {point['output_tokens']:g} | "
                     f"{point['cumulative_training_responses']} | {point['optimizer_updates']} | {point['speedup']:.6f} |")
    lines += ["", "## Prespecified sustained plateau", "",
              "After E58, scan k=1..49. Require max/min of E_k..E_(k+4) ≤1.01. "
              "Let m be their median. Every subsequent five-event rolling median, starting k+1..54, "
              "must lie in [m/1.01, m×1.01]. Select the earliest qualifying k. This is a descriptive "
              "heuristic, not evidence of convergence, and never stops training early.", "",
              f"Selection status: **{selection['status']}**; event: **{selection['plateau_event']}**.", "",
              "## Final repeated serving", "", f"Status: **{repeated['status']}**."]
    if repeated.get("status") == "completed":
        comparison = repeated["comparison"]
        low, high = comparison["time_reduction_percent_95_percent_interval"]
        lines += ["", "A is the selected plateau checkpoint; B is E58. Four pairs run AB, BA, AB, BA, "
                  "with all 256 requests per activation and actual request/count means across repeats. "
                  "Loading and activation costs remain separate from native serving time.", "",
                  f"E58 native time reduction versus plateau: **{comparison['second_time_reduction_percent']:.4f}%**, "
                  f"paired 95% request-bootstrap interval **[{low:.4f}, {high:.4f}]%** "
                  f"({BOOTSTRAP_DRAWS} draws, seed {BOOTSTRAP_SEED}).",
                  f"Paired outputs with differing tokens: {repeated['paired_outputs_with_different_tokens']}/1024; "
                  f"within-checkpoint requests with varying repeat outputs: {repeated['within_checkpoint_requests_with_varying_outputs']}/512."]
        lines += ["", "| Pair | Checkpoint | Native s | Outer request s | Loading s | Activation s |",
                  "|---:|:---|---:|---:|---:|---:|"]
        for activation in repeated["activation_costs"]:
            lines.append(f"| {activation['pair']} | {activation['arm']} | {activation['native_generation_seconds']:.6f} | "
                         f"{activation['request_seconds']:.6f} | {activation['loading_seconds']:.6f} | "
                         f"{activation['activation_elapsed_seconds']:.6f} |")
    lines += ["", "## Training and operating costs", "", costs["scope"], "",
              "Detailed event rows are in `event_costs.csv`; source audit paths are retained with every row. "
              "These costs are separate from the native development-panel serving curve.", "",
              "| Recorded component | Sum across completed audited events (s) |", "|:---|---:|"]
    for name, value in costs["totals"].items():
        lines.append(f"| {name} | {value:.6f} |")
    lines += ["", "## Retained checkpoints", "",
              "All model export locations are listed in `checkpoint_locations.csv`. Retired optimizer/RNG "
              "recovery states are deleted, not archived; their retirement receipts describe lost exact-resume capability.", "",
              "| Event | Export path | Recovery present at report time |", "|---:|:---|:---|"]
    for point in checkpoints:
        lines.append(f"| {point['event']} | `{point['checkpoint']}` | {point['recovery_present']} |")
    lines += ["", "## Limits", "",
              "One training trajectory and one fixed development panel. Plateau selection uses this same panel; "
              "the repeat interval is conditional on the selected checkpoints and does not cover selection or "
              "training-seed uncertainty. No extrapolation beyond E58, equivalence claim, algorithm modification, "
              "or automatic extension follows from a flat curve. Output-length changes can affect total serving time."]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--no-raw-verification", action="store_true", help="Incremental display only; never seals selection")
    parser.add_argument("--no-plot", action="store_true")
    arguments = parser.parse_args()
    result = analyze_curve(arguments.root, require_complete=arguments.require_complete,
                           verify_raw=not arguments.no_raw_verification, make_plot=not arguments.no_plot)
    print(json.dumps({"status": result["status"], "plateau": result["selection"]["plateau_event"]}))


if __name__ == "__main__":
    main()
