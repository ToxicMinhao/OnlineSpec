"""Summarize the fixed CIOD screen from saved, canonically validated executions.

The manifest supplies candidate identities and evaluator result paths. It does
not supply aggregated timings: those are rebuilt from each repeat's records.
"""

import argparse
import csv
from html import escape
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve_path(path, base):
    path = Path(path)
    return path if path.is_absolute() else base / path


def load_candidate(candidate, base):
    """Read three global timing repeats; reject partial or nonmatching panels."""
    rows, costs = [], []
    evaluations = candidate["evaluations"]
    if sorted(item["repeat"] for item in evaluations) != [1, 2, 3]:
        raise ValueError(f"{candidate['candidate_id']}: expected exactly three timing repeats")
    panel = None
    for evaluation in evaluations:
        result_path = resolve_path(evaluation["path"], base)
        result = read_json(result_path)
        if result["status"] != "completed" or not result["metrics_valid"]:
            raise ValueError(f"{candidate['candidate_id']}: incomplete evaluation {result_path}")
        records = read_json(resolve_path(result["records_path"], result_path.parent))
        ids = [row["record_id"] for row in records]
        if not ids or len(set(ids)) != len(ids) or len(ids) != result["planned_executions"]:
            raise ValueError(f"{candidate['candidate_id']}: each repeat must contain each request once")
        if panel is not None and set(ids) != panel:
            raise ValueError(f"{candidate['candidate_id']}: timing-repeat panels differ")
        panel = set(ids)
        for row in records:
            native = row.get("native_generation_seconds")
            outer = row["request_seconds"]
            if not row["valid"] or native is None or not np.isfinite(native) or native <= 0:
                raise ValueError(f"{candidate['candidate_id']}: invalid or missing native timing")
            if not np.isfinite(outer) or outer < native:
                raise ValueError(f"{candidate['candidate_id']}: outer/native timer boundaries disagree")
            rows.append({**row, "candidate_id": candidate["candidate_id"],
                         "trial": candidate["trial"], "event": candidate["event"],
                         "repeat": evaluation["repeat"]})
        costs.append({"candidate_id": candidate["candidate_id"],
                      "repeat": evaluation["repeat"], "result_path": str(result_path),
                      "loading_seconds": result["loading_seconds"],
                      "elapsed_seconds": result["elapsed_seconds"],
                      "engine_ownership": result["engine_ownership"]})

    requests = []
    for request_id in sorted(panel):
        repeated = [row for row in rows if row["record_id"] == request_id]
        for name in ("verification_calls", "accepted_draft_tokens", "output_tokens",
                     "committed_progress", "finish_reason"):
            if len({row[name] for row in repeated}) != 1:
                raise ValueError(f"{candidate['candidate_id']}: {name} differs across repeats for {request_id}")
        first = repeated[0]
        requests.append({"candidate_id": candidate["candidate_id"], "trial": candidate["trial"],
                         "event": candidate["event"], "record_id": request_id,
                         **{name: first[name] for name in (
                             "verification_calls", "accepted_draft_tokens", "output_tokens",
                             "committed_progress", "finish_reason")},
                         "mean_native_generation_seconds": float(np.mean([
                             row["native_generation_seconds"] for row in repeated])),
                         "mean_request_seconds": float(np.mean([
                             row["request_seconds"] for row in repeated]))})
    return requests, rows, costs


def compare_requests(candidate, baseline, indices):
    """Paired request bootstrap; repeats have already been averaged per request."""
    if [row["record_id"] for row in candidate] != [row["record_id"] for row in baseline]:
        raise ValueError("Candidates must use the identical ordered request panel")
    candidate_time = np.array([row["mean_native_generation_seconds"] for row in candidate])
    baseline_time = np.array([row["mean_native_generation_seconds"] for row in baseline])
    boot_ratio = candidate_time[indices].sum(1) / baseline_time[indices].sum(1)
    reduction = 100 * (1 - candidate_time.sum() / baseline_time.sum())
    interval = np.quantile(100 * (1 - boot_ratio), [0.025, 0.975])
    speed_interval = np.quantile(1 / boot_ratio, [0.025, 0.975])
    call_delta = np.array([old["verification_calls"] - new["verification_calls"]
                           for new, old in zip(candidate, baseline)])
    return {
        "relative_speedup": float(baseline_time.sum() / candidate_time.sum()),
        "relative_speedup_ci_low": float(speed_interval[0]),
        "relative_speedup_ci_high": float(speed_interval[1]),
        "latency_reduction_percent": float(reduction),
        "latency_reduction_ci_low": float(interval[0]),
        "latency_reduction_ci_high": float(interval[1]),
        "call_wins": int((call_delta > 0).sum()),
        "call_losses": int((call_delta < 0).sum()),
        "call_ties": int((call_delta == 0).sum()),
        "gross_calls_saved": int(call_delta.clip(0).sum()),
        "gross_calls_added": int((-call_delta).clip(0).sum()),
    }


def summarize_candidate(candidate, requests):
    counts = {name: sum(row[name] for row in requests)
              for name in ("verification_calls", "accepted_draft_tokens", "output_tokens",
                           "committed_progress", "mean_native_generation_seconds", "mean_request_seconds")}
    calls = counts["verification_calls"]
    return {
        **{key: value for key, value in candidate.items() if key != "evaluations"},
        "requests": len(requests), **counts,
        "accepted_draft_tokens_per_call": counts["accepted_draft_tokens"] / calls if calls else None,
        "output_progress_per_call": counts["output_tokens"] / calls if calls else None,
    }


def leaderboard(candidates, samples, baseline_id, indices):
    rows = []
    for candidate in candidates:
        row = summarize_candidate(candidate, samples[candidate["candidate_id"]])
        row.update(baseline_candidate=baseline_id)
        row.update(compare_requests(samples[candidate["candidate_id"]], samples[baseline_id], indices))
        rows.append(row)
    return sorted(rows, key=lambda row: (row["mean_native_generation_seconds"], row["candidate_id"]))


def choose_checkpoints(candidates, samples, trials):
    """E4 is a common stop option; select only repeatedly measured checkpoints."""
    parent = next(candidate for candidate in candidates if candidate["event"] == 4)
    choices = []
    for trial in trials:
        eligible = [parent] + [candidate for candidate in candidates if candidate["trial"] == trial]
        best = min(eligible, key=lambda candidate: (
            sum(row["mean_native_generation_seconds"] for row in samples[candidate["candidate_id"]]),
            candidate["event"], candidate["candidate_id"]))
        choices.append({**best, "selected_for_trial": trial})
    return choices


def load_curves(curve, base):
    rows = []
    for point in curve:
        result = read_json(resolve_path(point["evaluation"], base))
        if result["status"] != "completed" or not result["metrics_valid"]:
            raise ValueError(f"Incomplete curve point: {point['evaluation']}")
        rows.append({**point, **result["totals"], "probe_requests": result["valid_executions"]})
    return rows


def plot_curves(rows, output):
    """Write a standalone SVG without changing the qualified Python environment."""
    if not rows:
        return
    parent = [row for row in rows if row["event"] == 4]
    trials = sorted({row["trial"] for row in rows if row["event"] > 4})
    colors = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#222222"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="480" viewBox="0 0 1180 480">',
           '<rect width="1180" height="480" fill="white"/>',
           '<g font-family="sans-serif" font-size="12" fill="#222">',
           '<text x="590" y="24" text-anchor="middle" font-size="17">CIOD Stage A: fixed 64-request development probe</text>']
    low = min(row["mean_native_generation_seconds"] for row in rows)
    high = max(row["mean_native_generation_seconds"] for row in rows)
    padding = max((high - low) * 0.08, high * 0.01, 0.001)
    low, high = max(0, low - padding), high + padding
    for panel, (field, label) in enumerate((("total_feedback", "Total eligible feedback responses"),
                                           ("total_updates", "Total optimizer updates"))):
        left, top, width, height = 85 + panel * 550, 55, 450, 325
        xmin, xmax = min(row[field] for row in rows), max(row[field] for row in rows)
        span = max(xmax - xmin, 1)
        x = lambda value: left + (value - xmin) / span * width
        y = lambda value: top + height - (value - low) / (high - low) * height
        for tick in range(6):
            value = low + (high - low) * tick / 5
            pos = y(value)
            svg.append(f'<line x1="{left}" y1="{pos:.2f}" x2="{left+width}" y2="{pos:.2f}" stroke="#ddd"/>')
            svg.append(f'<text x="{left-8}" y="{pos+4:.2f}" text-anchor="end">{value:.2f}</text>')
            value = xmin + span * tick / 5
            svg.append(f'<text x="{x(value):.2f}" y="{top+height+21}" text-anchor="middle">{value:.0f}</text>')
        svg.extend([f'<path d="M{left},{top} V{top+height} H{left+width}" fill="none" stroke="#333"/>',
                    f'<text x="{left+width/2}" y="425" text-anchor="middle">{label}</text>',
                    f'<text transform="translate({left-60},{top+height/2}) rotate(-90)" text-anchor="middle">Summed native API seconds</text>'])
        for index, trial in enumerate(trials):
            points = sorted(parent + [row for row in rows if row["trial"] == trial and row["event"] > 4],
                            key=lambda row: row["event"])
            color = colors[index % len(colors)]
            coordinates = " ".join(f'{x(row[field]):.2f},{y(row["mean_native_generation_seconds"]):.2f}' for row in points)
            svg.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="2"/>')
            for row in points:
                svg.append(f'<circle cx="{x(row[field]):.2f}" cy="{y(row["mean_native_generation_seconds"]):.2f}" r="3" fill="{color}"><title>{escape(trial)} E{row["event"]}</title></circle>')
    for index, trial in enumerate(trials):
        left = 170 + index * 125
        svg.append(f'<line x1="{left}" y1="458" x2="{left+24}" y2="458" stroke="{colors[index % len(colors)]}" stroke-width="3"/>')
        svg.append(f'<text x="{left+30}" y="462">{escape(trial)}</text>')
    svg.append('</g></svg>')
    (output / "EVENT_CURVES.svg").write_text("\n".join(svg))


def markdown_table(rows, *, best=False):
    lines = ["| Recipe | Checkpoint | LR | Passes | Native seconds | Latency reduction vs A0 | Paired 95% interval | Calls |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        trial = row.get("selected_for_trial", row["trial"]) if best else row["trial"]
        lines.append(f"| {trial} | {row['candidate_id']} | {row['learning_rate']:g} | {row['passes']} | "
                     f"{row['mean_native_generation_seconds']:.3f} | {row['latency_reduction_percent']:+.3f}% | "
                     f"[{row['latency_reduction_ci_low']:+.3f}, {row['latency_reduction_ci_high']:+.3f}]% | "
                     f"{row['verification_calls']} |")
    return "\n".join(lines)


def qualification_costs(costs):
    """Keep disposable engineering checks separate from scientific trial work.

    Only recorded actual totals populate this view. Detailed attempts and any
    unknown work stay verbatim in SUMMARY.json's qualification supplements.
    """
    fields = ("status", "execution_commit", "presentations", "temporary_optimizer_steps",
              "startup_forwards", "startup_backwards", "generations", "wall_seconds",
              "worker_seconds_sum")
    return [{"check": Path(item["path"]).stem,
             **{field: item["record"].get(field) for field in fields},
             "source_path": item["path"], "source_sha256": item["sha256"]}
            for item in costs.get("qualification_supplements", [])]


def qualification_markdown(rows):
    if not rows:
        return "No separate engineering qualification supplement was supplied; this does not establish zero additional work."

    def value(item):
        if item is None:
            return "not recorded"
        return f"{item:.3f}" if isinstance(item, float) else str(item)

    lines = ["Disposable scheduling checks are additional engineering qualification, separate from parent/trial "
             "progress and the observer-OFF control. Their actual recorded work is retained even for failed or "
             "unfavorable outcomes; planned counts never replace missing actual counts.", "",
             "| Check | Retained status | Commit | Presentations | Temporary Adam steps | Startup F/B | Generations | Elapsed s | Summed worker s |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['check']} | {value(row['status'])} | `{value(row['execution_commit'])}` | "
                     f"{value(row['presentations'])} | {value(row['temporary_optimizer_steps'])} | "
                     f"{value(row['startup_forwards'])}/{value(row['startup_backwards'])} | "
                     f"{value(row['generations'])} | {value(row['wall_seconds'])} | "
                     f"{value(row['worker_seconds_sum'])} |")
    lines += ["", "`COLOCATION` is the earlier tiny training fixture; `FULL_COLOCATION` is the later complete-event "
              "check. The earlier fixture used a stricter training-plus-total-time gate; the full-event check uses "
              "total pair completion time for speed admission. Their outcomes must be interpreted under their own "
              "recorded protocols.", "",
              "Summed worker wall time counts overlapping workers separately. It is neither occupied GPU-card time "
              "nor GPU-kernel time when workers share a card. Elapsed time, worker sums and phase/component timers "
              "overlap and must not be added into a fabricated total. `QUALIFICATION_COSTS.csv` carries the source "
              "paths and digests; the full supplements, including failure/retry accounting, remain in `SUMMARY.json`. "
              "All checks remain charged to the original Stage A clock."]
    return "\n".join(lines)


def build_report(manifest_path, output):
    manifest_path, output = Path(manifest_path), Path(output)
    manifest = read_json(manifest_path)
    output.mkdir(parents=True, exist_ok=True)
    campaign_costs = manifest.get("costs", {})
    write_csv(output / "JOB_COSTS.csv", campaign_costs.get("jobs", []))
    engineering_costs = qualification_costs(campaign_costs)
    write_csv(output / "QUALIFICATION_COSTS.csv", engineering_costs)
    engineering_text = qualification_markdown(engineering_costs)
    event_costs, startup_costs = [], []
    for run in campaign_costs.get("training_audit", {}).get("runs", []):
        for event in run["events"]:
            event_costs.append({"trial": run["trial"], "event": event["event"],
                                "passes": event["passes"], "learning_rate": event["learning_rate"],
                                "presentations": event["presentations"], "optimizer_steps": event["optimizer_steps"],
                                "peak_training_cuda_bytes": event["peak_training_cuda_bytes"],
                                **event["costs"]})
            if event.get("startup") is not None:
                startup_costs.append({"trial": run["trial"], "event": event["event"], **event["startup"]})
    write_csv(output / "EVENT_COSTS.csv", event_costs)
    write_csv(output / "STARTUP_COSTS.csv", startup_costs)
    candidates = manifest["candidates"]
    if len({candidate["candidate_id"] for candidate in candidates}) != len(candidates):
        raise ValueError("Candidate checkpoint identities must be unique")
    samples, repeated, costs, failures = {}, [], [], []
    valid = []
    for candidate in candidates:
        try:
            request_rows, repeat_rows, measurement_costs = load_candidate(candidate, manifest_path.parent)
        except (ValueError, OSError, KeyError, TypeError) as error:
            failures.append({"candidate_id": candidate["candidate_id"], "error": str(error)})
            continue
        samples[candidate["candidate_id"]] = request_rows
        repeated.extend(repeat_rows)
        costs.extend(measurement_costs)
        valid.append(candidate)
    # A bad candidate is visible and excluded from valid comparisons, never
    # silently replaced. The common parent/A0 must be valid to define the views.
    parent = next((item for item in valid if item["event"] == 4), None)
    incumbent = next((item for item in valid if item["trial"] == "A0" and item["event"] == 12), None)
    write_csv(output / "PER_REQUEST.csv", [row for values in samples.values() for row in values])
    write_csv(output / "ALL_REPEATS.csv", repeated)
    write_csv(output / "MEASUREMENT_COSTS.csv", costs)
    (output / "FAILURES.json").write_text(json.dumps(failures, indent=2) + "\n")
    if parent is None or incumbent is None:
        summary = {"status": "incomplete_baseline", "execution_commit": manifest["execution_commit"],
                   "failures": failures, "trials": manifest["trials"],
                   "costs": manifest.get("costs", {})}
        (output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
        (output / "REPORT.md").write_text(
            "# CIOD Stage A: incomplete comparison\n\n"
            "Valid shared E4 and A0 E12 measurements are both required for the prespecified views. "
            "At least one is unavailable. Completed request/repeat records and failures remain saved; "
            "no replacement baseline or winner is selected. See SUMMARY.json and FAILURES.json.\n\n"
            "## Additional engineering qualification costs\n\n" + engineering_text + "\n")
        return summary
    request_ids = [row["record_id"] for row in samples[incumbent["candidate_id"]]]
    for candidate in valid:
        if [row["record_id"] for row in samples[candidate["candidate_id"]]] != request_ids:
            raise ValueError("Repeated candidate measurements use different request panels")
    if "request_ids" in manifest and request_ids != sorted(manifest["request_ids"]):
        raise ValueError("Measured request identities differ from the sealed selection panel")
    indices = np.random.default_rng(manifest["bootstrap_seed"]).integers(
        0, len(request_ids), size=(10_000, len(request_ids)))
    endpoints = [candidate for candidate in valid if candidate["event"] == 12]
    matched = leaderboard(endpoints, samples, incumbent["candidate_id"], indices)
    parent_context = leaderboard([parent], samples, incumbent["candidate_id"], indices)
    trials = [row["trial"] for row in manifest["trials"]
              if any(candidate["trial"] == row["trial"] and candidate["event"] == 12 for candidate in valid)]
    choices = choose_checkpoints(valid, samples, trials)
    best_incumbent = next(item for item in choices if item["selected_for_trial"] == "A0")
    best = leaderboard(choices, samples, best_incumbent["candidate_id"], indices)
    curve = load_curves(manifest.get("curve", []), manifest_path.parent)
    write_csv(output / "MATCHED_E12.csv", matched)
    write_csv(output / "BEST_MEASURED.csv", best)
    write_csv(output / "E4_CONTEXT.csv", parent_context)
    write_csv(output / "EVENT_CURVES.csv", curve)
    plot_curves(curve, output)
    repeat_totals = [{"candidate_id": candidate["candidate_id"], "repeat": repeat,
                      "native_generation_seconds": sum(row["native_generation_seconds"] for row in repeated
                          if row["candidate_id"] == candidate["candidate_id"] and row["repeat"] == repeat),
                      "request_seconds": sum(row["request_seconds"] for row in repeated
                          if row["candidate_id"] == candidate["candidate_id"] and row["repeat"] == repeat)}
                     for candidate in valid for repeat in (1, 2, 3)]
    write_csv(output / "REPEAT_TOTALS.csv", repeat_totals)
    challengers = [row["selected_for_trial"] for row in best
                   if row["selected_for_trial"] != "A0" and row["event"] > 4][:2]
    late_trends = []
    for trial in trials:
        points = sorted([row for row in curve if row["trial"] == trial and row["event"] > 4],
                        key=lambda row: row["event"])[-3:]
        if len(points) == 3:
            times = [row["mean_native_generation_seconds"] for row in points]
            late_trends.append({"trial": trial, "events": [row["event"] for row in points],
                                "native_seconds": times,
                                "consecutive_decreases": times[0] > times[1] > times[2]})
    summary = {"status": "completed" if not failures and all(row["status"] == "completed" for row in manifest["trials"]) else "partial",
               "execution_commit": manifest["execution_commit"],
               "bootstrap": {"draws": 10_000, "seed": manifest["bootstrap_seed"],
                             "unit": "paired request identity after averaging three repeats"},
               "matched_e12": matched, "best_measured": best, "e4_context": parent_context,
               "failures": failures, "trials": manifest["trials"],
               "costs": manifest.get("costs", {}), "parent": manifest.get("parent", {}),
               "qualification": manifest.get("qualification", {}),
               "point_ranked_challengers": challengers,
               "late_probe_trends": late_trends,
               "checkpoint_locations": {item["candidate_id"]: item["checkpoint"] for item in candidates}}
    (output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    winner = best[0]
    recommendation = ("The shared E4 parent is the fastest best-measured stopping option. "
                      "Further adaptation did not improve its observed development latency."
                      if winner["event"] == 4 else
                      f"The fastest best-measured point is {winner['candidate_id']}. Its observed latency reduction "
                      f"versus A0's best measured point is {winner['latency_reduction_percent']:+.3f}% "
                      f"(paired 95% interval [{winner['latency_reduction_ci_low']:+.3f}, "
                      f"{winner['latency_reduction_ci_high']:+.3f}]%).")
    next_stage = ("The point-ranked shortlist alongside A0 is " + ", ".join(challengers) + "."
                  if challengers else "No trained challenger enters the shortlist; the common E4 stopping option leads.")
    late_improvers = [item["trial"] for item in late_trends if item["consecutive_decreases"]]
    text = f"""# CIOD Stage A recipe search

Execution commit: `{manifest['execution_commit']}`. This screen varies only learning rate and passes after one shared E4 parent. It does not establish a globally optimal recipe or a full-horizon benefit.

{recommendation}

## Matched E12 endpoints

All endpoints have equal eligible-feedback exposure, but different optimizer-update counts. Baseline: `{incumbent['candidate_id']}`.

{markdown_table(matched)}

## Best repeatedly measured checkpoint per recipe

The shared E4 parent is a valid stopping option for every recipe. Baseline: `{best_incumbent['candidate_id']}`. These are development-selected measured checkpoints, not an unbiased final test or an exhaustive search over stopping points.

{markdown_table(best, best=True)}

## Next-stage recommendation

{next_stage} This is a development shortlist, not a claim of superiority or permission to launch another stage. Recipes with decreasing latency over their last three coarse probes are {', '.join(late_improvers) or 'none'}. Their raw late trends are retained in SUMMARY.json for review of a slower-improving contender; one-repeat curves alone do not establish continued improvement. Keep unresolved contenders visible when deciding the longer confirmation.

## Measurement and interpretation

Primary latency is elapsed synchronous native generation API time. It excludes surrounding trace RPCs and file handling, loading, training and predictor fitting; it is not GPU-kernel-only time or a demonstrated instrumentation-free deployment latency. Outer request time is retained separately. Ratios use summed matched per-request means over three repeats, never an average of request speedup ratios. Verification calls use one repeat-consistent trajectory per request.

Paired percentile intervals use 10,000 request-identity bootstrap draws with seed `{manifest['bootstrap_seed']}`. They describe request/timing variation conditional on these selected checkpoints. They neither quantify independent training-seed variation nor remove development-selection optimism. A point lead with an interval spanning zero is unresolved; no equivalence or forced unique winner is claimed. Learning-rate × passes does not define an equivalent AdamW trajectory.

Acceptance is accepted draft tokens divided by verification calls; output progress per call uses final output-token count. The E4 comparison is in `E4_CONTEXT.csv`; its feedback exposure differs from E12. Coarse event probes have one repeat and serve trajectory monitoring, not precise evidence for tiny timing differences.

## Evidence and costs

`MATCHED_E12.csv`, `BEST_MEASURED.csv`, `EVENT_CURVES.csv`, `PER_REQUEST.csv`, `ALL_REPEATS.csv`, `REPEAT_TOTALS.csv` and `MEASUREMENT_COSTS.csv` retain the tables. `SUMMARY.json` binds checkpoint locations, parent/fork/observer checks, requested/effective recipes and separately recorded costs. `FAILURES.json` retains invalid or incomplete candidate measurement failures. Trial status is retained even when no endpoint is measurable. Monitoring cost is part of the search, not ordinary unmonitored deployment cost.

`JOB_COSTS.csv`, `EVENT_COSTS.csv` and `STARTUP_COSTS.csv` separate worker wall time, event components and disposable startup. Teacher preparation is nested inside feedback preparation. Event/component times and process elapsed time overlap; they must not be summed into a fabricated total. Summed worker wall time is not occupied GPU-card time when workers overlap on one card. `EVENT_CURVES.svg` is the standalone curve figure.

## Additional engineering qualification costs

{engineering_text}

Measured candidates: {len(valid)} of {len(candidates)}. Invalid/incomplete candidates: {len(failures)}. No missing candidate was replaced. The implementation and this report stop at Stage A; longer confirmation requires a separately declared startup policy and follow-up decision.
"""
    (output / "REPORT.md").write_text(text)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_report(args.manifest, args.output)


if __name__ == "__main__":
    main()
