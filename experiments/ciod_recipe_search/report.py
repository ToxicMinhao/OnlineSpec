"""Summarize the fixed CIOD screen from saved, repeat-validated executions.

The manifest supplies candidate identities and evaluator result paths. It does
not supply aggregated timings: those are rebuilt from each repeat's records.
"""

import argparse
import csv
import hashlib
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
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)


def resolve_path(path, base):
    path = Path(path)
    return path if path.is_absolute() else base / path


def reference_comparison(raw, reference):
    """Rebuild output agreement from retained tokens, including legacy records."""
    actual, expected = raw["response_ids"], reference["response_ids"]
    positions = [index for index, (left, right) in enumerate(zip(actual, expected))
                 if left != right]
    positions.extend(range(min(len(actual), len(expected)), max(len(actual), len(expected))))
    tokens_match = not positions
    termination_match = raw["finish_reason"] == reference["finish_reason"]
    matched = tokens_match and termination_match
    return {"canonical_match": matched, "reference_tokens_match": tokens_match,
            "reference_termination_match": termination_match,
            "reference_output_tokens": len(expected),
            "reference_finish_reason": reference["finish_reason"],
            "first_difference": positions[0] if positions else None,
            "mismatch_positions": len(positions), "differing_token_positions": positions,
            "token_differences": [{"position": index,
                                   "actual": actual[index] if index < len(actual) else None,
                                   "reference": expected[index] if index < len(expected) else None}
                                  for index in positions],
            "reference_sha256": hashlib.sha256(json.dumps({key: reference[key] for key in
                ("record_id", "prompt_ids", "response_ids", "finish_reason")}, sort_keys=True).encode()).hexdigest(),
            "comparison_classification": "canonical_match" if matched else "unclassified_difference"}


def load_evaluation(result_path):
    """Read raw trajectories even for incomplete attempts; never infer token equality."""
    result_path = Path(result_path)
    result = read_json(result_path)
    records = read_json(resolve_path(result["records_path"], result_path.parent))
    reference_path = resolve_path(result["references_path"], result_path.parent)
    references = read_json(reference_path)
    rows, trajectories = [], {}
    for row in records:
        raw_path = resolve_path(row["raw_path"], result_path.parent)
        raw = read_json(raw_path)
        request_id = row["record_id"]
        reference = references[request_id]
        if (raw["record_id"] != request_id or reference["record_id"] != request_id
                or raw["prompt_ids"] != reference["prompt_ids"]):
            raise ValueError(f"Reference/raw request identity mismatch: {raw_path}")
        if raw["checkpoint"] != result["checkpoint"]:
            raise ValueError(f"Raw/result checkpoint identity differs: {raw_path}")
        for field in ("request_ordinal", "repeat", "finish_reason", "verification_calls", "accepted_draft_tokens",
                      "committed_progress", "output_tokens"):
            if row[field] != raw[field]:
                raise ValueError(f"Raw/record {field} differs: {raw_path}")
        if raw["output_tokens"] != len(raw["response_ids"]):
            raise ValueError(f"Raw output-token count differs: {raw_path}")
        rows.append({**row, **reference_comparison(raw, reference),
                     "raw_path": str(raw_path), "references_path": str(reference_path),
                     "reference_policy": result.get("reference_policy", "exact"),
                     "source_status": result["status"]})
        trajectories[str(raw_path)] = (raw["response_ids"], raw["finish_reason"])
    return result, rows, trajectories


def load_candidate(candidate, base):
    """Read three global timing repeats; reject partial or nonmatching panels."""
    rows, costs, trajectories = [], [], {}
    evaluations = candidate["evaluations"]
    if sorted(item["repeat"] for item in evaluations) != [1, 2, 3]:
        raise ValueError(f"{candidate['candidate_id']}: expected exactly three timing repeats")
    if len({str(resolve_path(item["path"], base)) for item in evaluations}) != 3:
        raise ValueError(f"{candidate['candidate_id']}: timing repeats must use three distinct evaluations")
    panel = None
    for evaluation in evaluations:
        result_path = resolve_path(evaluation["path"], base)
        result, records, raw_trajectories = load_evaluation(result_path)
        if result["checkpoint"] != candidate["checkpoint"]:
            raise ValueError(f"{candidate['candidate_id']}: result/candidate checkpoint identity differs")
        if result["status"] != "completed" or not result["metrics_valid"]:
            raise ValueError(f"{candidate['candidate_id']}: incomplete evaluation {result_path}")
        ids = [row["record_id"] for row in records]
        if not ids or len(set(ids)) != len(ids) or len(ids) != result["planned_executions"]:
            raise ValueError(f"{candidate['candidate_id']}: each repeat must contain each request once")
        if panel is not None and ids != panel:
            raise ValueError(f"{candidate['candidate_id']}: timing-repeat panel order differs")
        panel = ids
        trajectories.update(raw_trajectories)
        for ordinal, row in enumerate(records):
            if row["request_ordinal"] != ordinal or row["repeat"] != 1:
                raise ValueError(f"{candidate['candidate_id']}: invalid ordinal/local repeat mapping")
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
                      "new_executions": result.get("new_executions"),
                      "reused_executions": result.get("reused_executions"),
                      "engine_ownership": result["engine_ownership"]})

    requests = []
    for request_id in sorted(panel):
        repeated = [row for row in rows if row["record_id"] == request_id]
        if any(trajectories[row["raw_path"]] != trajectories[repeated[0]["raw_path"]]
               for row in repeated[1:]):
            raise ValueError(f"{candidate['candidate_id']}: output tokens/termination differ across repeats for {request_id}")
        for name in ("verification_calls", "accepted_draft_tokens", "output_tokens",
                     "committed_progress", "finish_reason", "reference_sha256"):
            if len({row[name] for row in repeated}) != 1:
                raise ValueError(f"{candidate['candidate_id']}: {name} differs across repeats for {request_id}")
        if len({row["raw_path"] for row in repeated}) != 3:
            raise ValueError(f"{candidate['candidate_id']}: timing repeats reuse a raw execution for {request_id}")
        first = repeated[0]
        if any(not row["canonical_match"] and row["reference_policy"] == "exact" for row in repeated):
            raise ValueError(f"{candidate['candidate_id']}: a completed strict evaluation contains a canonical mismatch")
        requests.append({"candidate_id": candidate["candidate_id"], "trial": candidate["trial"],
                         "event": candidate["event"], "record_id": request_id,
                         **{name: first[name] for name in (
                             "verification_calls", "accepted_draft_tokens", "output_tokens",
                             "committed_progress", "finish_reason", "canonical_match",
                             "reference_tokens_match", "reference_termination_match",
                             "reference_output_tokens", "reference_finish_reason",
                             "first_difference", "mismatch_positions", "differing_token_positions", "comparison_classification",
                             "reference_sha256")},
                         "mean_native_generation_seconds": float(np.mean([
                             row["native_generation_seconds"] for row in repeated])),
                         "mean_request_seconds": float(np.mean([
                             row["request_seconds"] for row in repeated]))})
    return requests, rows, costs


def collect_reference_observations(manifest, base):
    """Include final repeats, probes and separately recorded warmup/failure attempts."""
    sources = [{"scope": "final", "candidate_id": candidate["candidate_id"],
                "trial": candidate["trial"], "event": candidate["event"],
                "repeat": evaluation["repeat"], "evaluation": evaluation["path"]}
               for candidate in manifest["candidates"] for evaluation in candidate["evaluations"]]
    sources += [{**point, "scope": "probe"} for point in manifest.get("curve", [])]
    sources += manifest.get("reference_observations", [])
    observations, failures, seen = [], [], set()
    checkpoints = {item["candidate_id"]: item["checkpoint"] for item in manifest["candidates"]}
    for source in sources:
        path = resolve_path(source.get("evaluation", source.get("path")), base)
        identity = (source["scope"], str(path))
        if identity in seen:
            continue
        seen.add(identity)
        metadata = {key: source[key] for key in
                    ("scope", "candidate_id", "trial", "event", "repeat", "attempt") if key in source}
        metadata["source_path"] = str(path)
        try:
            if source["scope"] == "warmup":
                reference_path = resolve_path(source["references"], base)
                references = read_json(reference_path)
                rows = []
                for raw in read_json(path):
                    reference = references[raw["record_id"]]
                    if "prompt_ids" in raw and raw["prompt_ids"] != reference["prompt_ids"]:
                        raise ValueError(f"Warmup/reference prompt mismatch: {path}")
                    checkpoint = source.get("checkpoint", checkpoints.get(source.get("candidate_id")))
                    if checkpoint is not None and "checkpoint" in raw and raw["checkpoint"] != checkpoint:
                        raise ValueError(f"Warmup/candidate checkpoint identity differs: {path}")
                    rows.append({**raw, **reference_comparison(raw, reference),
                                 "output_tokens": len(raw["response_ids"]),
                                 "checkpoint_identity_verified": (True if checkpoint is not None
                                                                    and "checkpoint" in raw else None),
                                 "references_path": str(reference_path), "raw_path": str(path)})
            else:
                _, rows, _ = load_evaluation(path)
            observations.extend({**row, **metadata} for row in rows)
        except (ValueError, OSError, KeyError, TypeError) as error:
            failures.append({**metadata, "error": str(error)})
    return observations, failures


def summarize_reference_observations(observations):
    groups = {}
    for row in observations:
        key = tuple(row.get(field) for field in ("scope", "candidate_id", "trial", "event", "attempt"))
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, rows in groups.items():
        mismatches = sum(not row["canonical_match"] for row in rows)
        differing_requests = len({row["record_id"] for row in rows if not row["canonical_match"]})
        request_count = len({row["record_id"] for row in rows})
        termination_mismatches = sum(not row["reference_termination_match"] for row in rows)
        summaries.append({**dict(zip(("scope", "candidate_id", "trial", "event", "attempt"), key)),
                          "executions": len(rows), "requests": request_count,
                          "new_execution_rows": sum(row.get("measurement_origin", "new_execution") == "new_execution" for row in rows),
                          "reused_execution_rows": sum(row.get("measurement_origin") == "retained_execution" for row in rows),
                          "valid_executions": sum(row.get("valid") is True for row in rows),
                          "invalid_executions": sum(row.get("valid") is False for row in rows),
                          "validity_unrecorded": sum("valid" not in row for row in rows),
                          "canonical_mismatches": mismatches, "mismatch_rate": mismatches / len(rows),
                          "differing_requests": differing_requests,
                          "request_mismatch_rate": differing_requests / request_count,
                          "token_mismatches": sum(not row["reference_tokens_match"] for row in rows),
                          "termination_mismatches": termination_mismatches,
                          "mean_output_tokens": sum(row["output_tokens"] for row in rows) / len(rows),
                          "mean_reference_output_tokens": sum(row["reference_output_tokens"] for row in rows) / len(rows),
                          "output_termination_counts": {reason: sum(row["finish_reason"] == reason for row in rows)
                                                       for reason in sorted({row["finish_reason"] for row in rows})},
                          "reference_termination_counts": {reason: sum(row["reference_finish_reason"] == reason for row in rows)
                                                          for reason in sorted({row["reference_finish_reason"] for row in rows})}})
    return summaries


def validate_candidate_warmups(candidate, repeated, observations):
    """Warmups are unscored, but must reproduce their own scored checkpoint."""
    scored = {(row["repeat"], row["record_id"]): row for row in repeated}
    for warmup in observations:
        if warmup["scope"] != "warmup" or warmup.get("candidate_id") != candidate["candidate_id"]:
            continue
        timed = scored[(warmup["repeat"], warmup["record_id"])]
        raw = read_json(timed["raw_path"])
        if warmup["checkpoint"] != candidate["checkpoint"] or warmup["prompt_ids"] != raw["prompt_ids"]:
            raise ValueError(f"{candidate['candidate_id']}: warmup checkpoint/input differs from its scored execution")
        if warmup["reference_sha256"] != timed["reference_sha256"]:
            raise ValueError(f"{candidate['candidate_id']}: warmup canonical reference differs from its scored execution")
        if (warmup["response_ids"] != raw["response_ids"]
                or warmup["finish_reason"] != raw["finish_reason"]):
            raise ValueError(f"{candidate['candidate_id']}: warmup output differs from its own scored checkpoint")


def reference_markdown(summaries, failures):
    text = ["Cross-checkpoint canonical-output differences are recorded under the authorized reporting policy. "
            "They do not remove requests from the primary fixed-panel timing or call totals. Same-checkpoint "
            "tokens, termination and verification counts must still agree across all three activations. "
            "A difference is unclassified unless separate diagnostic evidence establishes its cause; this report "
            "does not claim strict losslessness or that every difference is numerical.", "",
            "| Scope | Candidate/trial | Attempt | Executions | Canonical differences | Termination differences | Mean output/reference tokens |",
            "|---|---|---|---:|---:|---:|---:|"]
    for row in summaries:
        text.append(f"| {row['scope']} | {row['candidate_id'] or row['trial']} | {row['attempt'] or 'current'} | "
                    f"{row['executions']} | {row['canonical_mismatches']} ({100*row['mismatch_rate']:.2f}%) | "
                    f"{row['termination_mismatches']} | {row['mean_output_tokens']:.2f}/{row['mean_reference_output_tokens']:.2f} |")
    text += ["", "`REFERENCE_DIFFERENCES.csv` preserves every observed differing execution, token positions/values, "
             "termination, lengths and raw/reference paths. `REFERENCE_SUMMARY.csv` and SUMMARY.json retain all "
             "scope denominators and termination counts, including warmups and preserved failed attempts. "
             "Warmups and historical failed attempts do not enter primary scores. Changes in output length or "
             "content can affect timing and call counts, so the primary result is a fixed-request comparison, "
             "not a guaranteed identical-output speedup. A resumed probe can reuse prior completed executions: "
             "their original timings and measurement_origin/reused_from fields remain explicit. Reused rows "
             "are not new generations; a preserved original and its reused representation must not be counted twice."]
    if failures:
        text += ["", f"Reference evidence could not be reconstructed for {len(failures)} supplied sources; "
                 "see REFERENCE_EVIDENCE_FAILURES.json. These are missing evidence, not zero differences."]
    return "\n".join(text)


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


def canonical_sensitivity(candidates, samples, primary_views, seed):
    """One shared subset; retain full-panel checkpoint choices and table order."""
    candidate_ids = [item["candidate_id"] for item in candidates]
    first = samples[candidate_ids[0]]
    request_ids = [row["record_id"] for index, row in enumerate(first)
                   if all(samples[name][index]["canonical_match"] for name in candidate_ids)]
    result = {"status": "completed" if request_ids else "empty_common_subset",
              "scope": "intersection across all valid repeatedly measured candidates",
              "candidate_ids": candidate_ids, "requests": len(request_ids),
              "full_panel_requests": len(first), "request_ids": request_ids,
              "selection": "full-panel checkpoint choices and order retained; no subset reselection",
              "bootstrap": {"draws": 10_000, "seed": seed}, "comparisons": []}
    if not request_ids:
        return result  # No denominator, point estimate or interval can be defined.
    selected = set(request_ids)
    subset = {name: [row for row in rows if row["record_id"] in selected]
              for name, rows in samples.items()}
    indices = np.random.default_rng(seed).integers(0, len(request_ids), size=(10_000, len(request_ids)))
    for view, rows in primary_views.items():
        for row in rows:
            candidate_id, baseline = row["candidate_id"], row["baseline_candidate"]
            result["comparisons"].append({"view": view, "candidate_id": candidate_id,
                "selected_for_trial": row.get("selected_for_trial"), "baseline_candidate": baseline,
                "requests": len(request_ids),
                **compare_requests(subset[candidate_id], subset[baseline], indices)})
    return result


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
    observations, evidence_failures = collect_reference_observations(manifest, manifest_path.parent)
    reference_summary = summarize_reference_observations(observations)
    differences = [{key: value for key, value in row.items()
                    if key not in ("response_ids", "prompt_ids", "trace")}
                   for row in observations if not row["canonical_match"]]
    write_csv(output / "REFERENCE_DIFFERENCES.csv", differences)
    write_csv(output / "REFERENCE_SUMMARY.csv", reference_summary)
    (output / "REFERENCE_EVIDENCE_FAILURES.json").write_text(json.dumps(evidence_failures, indent=2) + "\n")
    reference_text = reference_markdown(reference_summary, evidence_failures)
    candidates = manifest["candidates"]
    if len({candidate["candidate_id"] for candidate in candidates}) != len(candidates):
        raise ValueError("Candidate checkpoint identities must be unique")
    samples, repeated, costs, failures = {}, [], [], []
    valid = []
    for candidate in candidates:
        try:
            request_rows, repeat_rows, measurement_costs = load_candidate(candidate, manifest_path.parent)
            if any(row["scope"] == "warmup" and row.get("candidate_id") == candidate["candidate_id"]
                   for row in evidence_failures):
                raise ValueError(f"{candidate['candidate_id']}: supplied warmup evidence is incomplete or invalid")
            validate_candidate_warmups(candidate, repeat_rows, observations)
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
                   "reference_summary": reference_summary, "reference_evidence_failures": evidence_failures,
                   "costs": manifest.get("costs", {})}
        (output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
        (output / "REPORT.md").write_text(
            "# CIOD Stage A: incomplete comparison\n\n"
            "Valid shared E4 and A0 E12 measurements are both required for the prespecified views. "
            "At least one is unavailable. Completed request/repeat records and failures remain saved; "
            "no replacement baseline or winner is selected. See SUMMARY.json and FAILURES.json.\n\n"
            "## Output agreement\n\n" + reference_text + "\n\n"
            "## Additional engineering qualification costs\n\n" + engineering_text + "\n")
        return summary
    request_ids = [row["record_id"] for row in samples[incumbent["candidate_id"]]]
    for candidate in valid:
        if [row["record_id"] for row in samples[candidate["candidate_id"]]] != request_ids:
            raise ValueError("Repeated candidate measurements use different request panels")
        if [row["reference_sha256"] for row in samples[candidate["candidate_id"]]] != [
                row["reference_sha256"] for row in samples[incumbent["candidate_id"]]]:
            raise ValueError("Measured candidates use different canonical references")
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
    sensitivity = canonical_sensitivity(valid, samples,
        {"matched_e12": matched, "best_measured": best, "e4_context": parent_context}, manifest["bootstrap_seed"])
    sensitivity["excluded_invalid_candidates"] = [item["candidate_id"] for item in failures]
    sensitivity["complete_candidate_coverage"] = not failures
    write_csv(output / "EXACT_CANONICAL_SENSITIVITY.csv", sensitivity["comparisons"])
    (output / "EXACT_CANONICAL_SUBSET.json").write_text(json.dumps(sensitivity, indent=2) + "\n")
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
    summary = {"status": "completed" if not failures and not evidence_failures and all(row["status"] == "completed" for row in manifest["trials"]) else "partial",
               "execution_commit": manifest["execution_commit"],
               "bootstrap": {"draws": 10_000, "seed": manifest["bootstrap_seed"],
                             "unit": "paired request identity after averaging three repeats"},
               "matched_e12": matched, "best_measured": best, "e4_context": parent_context,
               "reference_summary": reference_summary, "reference_evidence_failures": evidence_failures,
               "exact_canonical_sensitivity": sensitivity,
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

## Output agreement and common-subset sensitivity

{reference_text}

The common exact-canonical subset contains {sensitivity['requests']} of {sensitivity['full_panel_requests']} requests across all {len(valid)} valid repeatedly measured candidates. Its status is `{sensitivity['status']}`. `EXACT_CANONICAL_SUBSET.json` seals those identities and candidate scope; `EXACT_CANONICAL_SENSITIVITY.csv` reports paired comparisons on that single common subset. Full-panel checkpoint choices, table order and baseline identities remain unchanged. This is a sensitivity analysis, not a replacement primary panel or an opportunity to select a different winner. An empty subset has no estimate or interval. Invalid/incomplete candidates are explicitly listed outside its scope; their missing trajectories cannot establish canonical agreement.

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
