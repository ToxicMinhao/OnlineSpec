"""Build the local full-event scheduling report from retained native receipts.

This uses only the standard library and never reads model tensors or runs work.
Pass the original remote attempt root explicitly when reading a compact transfer.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time


NAMES = ("serial-a", "serial-b", "concurrent-a", "concurrent-b")
EXPECTED = {"eligible_feedback": 512, "presentations": 1024, "adam_steps": 512,
            "startup_forwards": 8, "startup_backwards": 8, "startup_adam_steps": 0,
            "predictor_response_forwards": 512, "evaluation_generations": 256}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Evidence:
    def __init__(self, root, remote_root):
        self.root, self.remote_root = Path(root), Path(remote_root)
        self.missing = []

    def resolve(self, value):
        path = Path(value)
        if path.is_absolute():
            path = self.root / path.relative_to(self.remote_root)
        else:
            path = self.root / path
        return path

    def optional(self, value):
        path = self.resolve(value)
        if not path.exists():
            self.missing.append(str(path))
            return None
        return read(path)


def summation(rows, key):
    values = [row.get(key) for row in rows]
    return sum(values) if values and all(value is not None for value in values) else None


def flat_costs(run, jobs, totals):
    """Expose actual totals for the final campaign table without imputing work."""
    run = run or {}
    return {"status": run.get("status"), "execution_commit": run.get("execution_commit"),
            "presentations": totals.get("presentations"),
            "temporary_optimizer_steps": totals.get("adam_steps"),
            "startup_forwards": totals.get("startup_forwards"),
            "startup_backwards": totals.get("startup_backwards"),
            "generations": totals.get("complete_response_generations"),
            "wall_seconds": run.get("elapsed_seconds"),
            "worker_seconds_sum": summation(jobs, "elapsed_seconds")}


def summarize_job(evidence, name):
    directory = evidence.root / name
    receipt = evidence.optional(f"{name}/receipt.json")
    output = {"name": name, "status": receipt["status"] if receipt else "receipt_missing",
              "receipt": str(directory / "receipt.json"), "work": {}, "cost_seconds": {}}
    if receipt:
        output.update({key: receipt.get(key) for key in
                       ("execution_commit", "physical_gpu", "started_epoch", "ended_epoch",
                        "elapsed_seconds", "error")})
    result = receipt.get("result", {}) if receipt else {}
    if result.get("final_draft"):
        event_dir = evidence.resolve(result["final_draft"]).parent
    else:
        matches = list(directory.glob("events/*/event-005"))
        if len(matches) != 1:
            output["unavailable_event_directories"] = [str(path) for path in matches]
            return output
        event_dir = matches[0]
    relative = event_dir.relative_to(evidence.root)
    event = evidence.optional(relative / "result.json")
    collection = evidence.optional(relative / "collection/result.json")
    outcomes = evidence.optional(relative / "collection/outcomes.json")
    startup = evidence.optional(relative / "training_startup.json")
    predictor = evidence.optional(relative / "predictor/result.json")
    serving = evidence.optional(relative / "serving.json")
    work, costs = output["work"], output["cost_seconds"]
    output["event_result"] = str(event_dir / "result.json")
    output["event_status"] = event.get("status") if event else None
    output["checkpoint"] = result.get("final_draft")
    # Save partial work explicitly. A missing receipt is unknown, never zero.
    work["native_trace_files"] = len(list((event_dir / "native").glob("[0-9]*.json")))
    output["native_trace_file_scope"] = ("Artifact inventory only: a generation may produce both an engine JSON "
                                         "and a trace JSON. Count completed generations from collection outcomes.")
    if outcomes is not None:
        work.update(feedback_generations=len(outcomes),
                    eligible_feedback=sum(row["training_eligible"] for row in outcomes),
                    ineligible_feedback=sum(not row["training_eligible"] for row in outcomes))
        costs.update(collection=summation(outcomes, "collection_seconds"),
                     feedback_preparation=summation(outcomes, "feedback_preparation_seconds"))
        preparation = [evidence.optional(row["preparation_path"]) for row in outcomes]
        if all(row is not None for row in preparation):
            costs["teacher_preparation_nested"] = summation(preparation, "teacher_preparation_seconds")
            work["terminal_teacher_forwards"] = sum(row["terminal_forward_count"] for row in preparation)
    if collection:
        output["collection_counts_agree"] = (collection["consumed_requests"] == work.get("feedback_generations")
                                              and collection["training_responses"] == work.get("eligible_feedback"))
    presentations = event_dir / "presentations.jsonl"
    if presentations.exists():
        rows = [json.loads(line) for line in presentations.read_text().splitlines()]
        work["recorded_presentations"] = len(rows)
        work["recorded_adam_rows"] = sum(row.get("optimizer_step") is not None for row in rows)
    if event:
        training = event["training"]
        output["recipe"] = event["recipe"]
        output["cumulative_optimizer_steps"] = event["cumulative_optimizer_steps"]
        output["cumulative_presentations"] = event["cumulative_presentations"]
        work.update(presentations=training["presentations"], adam_steps=training["optimizer_steps"])
        costs.update(training=training["training_seconds"],
                     training_activation=event["training_activation_seconds"],
                     publication_and_offload=event["publication_and_offload_seconds"])
        output["peak_training_cuda_bytes"] = event["peak_training_cuda_bytes"]
    if startup:
        work.update(startup_forwards=startup["forwards"], startup_backwards=startup["backwards"],
                    startup_adam_steps=startup["optimizer_steps"])
        costs["compiler_startup"] = startup["seconds"]
    if predictor:
        costs.update(predictor_before=predictor["before_seconds"], predictor_after=predictor["after_seconds"],
                     predictor_fit=predictor["fit"]["wall_seconds"])
        output["predictor_work"] = {key: predictor[key] for key in ("before_work", "after_work")}
        work["predictor_response_forwards"] = sum(predictor[key]["response_forwards"]
                                                 for key in ("before_work", "after_work"))
        work["predictor_head_chunks"] = sum(predictor[key]["head_chunks"]
                                           for key in ("before_work", "after_work"))
    if serving:
        costs.update(collection_engine_loading=serving["loading_seconds"],
                     collection_engine_shutdown=serving.get("shutdown_seconds"))
    if result.get("final_evaluation_path"):
        evaluation = evidence.optional(result["final_evaluation_path"])
        if evaluation:
            work["evaluation_generations"] = evaluation["valid_executions"] + evaluation["invalid_executions"]
            output["evaluation_validity"] = {key: evaluation[key] for key in
                ("status", "valid_executions", "invalid_executions", "failed_executions", "unattempted_executions")}
            costs.update(final_evaluation_elapsed=evaluation["elapsed_seconds"],
                         final_engine_loading=evaluation["loading_seconds"])
            records = evidence.optional(evaluation["records_path"])
            if records is not None:
                costs.update(final_request=summation(records, "request_seconds"),
                             final_native_generation=summation(records, "native_generation_seconds"))
    if "feedback_generations" in work and "evaluation_generations" in work:
        work["complete_response_generations"] = work["feedback_generations"] + work["evaluation_generations"]
    output["partial_work_caveat"] = (None if output["status"] == "completed" else
        "Saved records are observed work only; an interrupted operation may have unknown completion. "
        "Do not infer missing work as zero or claim exact optimizer applications from a partial log.")
    return output


def phase_costs(path):
    """Summarize waits and lease spans; these are not CUDA utilization measures."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    active, intervals, waits = {}, [], []
    for row in rows:
        token = row["token"]
        if row["action"] == "granted":
            active[token] = row
            waits.append({"worker_id": row["worker_id"], "phase": row["phase"],
                          "wait_seconds": row["wait_seconds"]})
        elif row["action"] == "released" and token in active:
            begin = active.pop(token)
            intervals.append((begin["granted_epoch"], row["epoch"]))
    union = []
    for begin, end in sorted(intervals):
        if union and begin <= union[-1][1]:
            union[-1][1] = max(union[-1][1], end)
        else:
            union.append([begin, end])
    return {"lease_wait_seconds_sum": sum(row["wait_seconds"] for row in waits), "waits": waits,
            "lease_active_worker_seconds_sum": sum(end - begin for begin, end in intervals),
            "lease_active_union_seconds": sum(end - begin for begin, end in union),
            "open_tokens": sorted(active),
            "scope": "Allocated phase lifetimes include CPU/readout/publication work; not measured GPU utilization."}


def build(root, remote_root, clock, output, prior_attempts):
    evidence = Evidence(root, remote_root)
    run, plan = evidence.optional("RUN.json"), evidence.optional("PLAN.json")
    comparison = evidence.optional("COMPARISON.json")
    phases = evidence.optional("PHASE_AUDIT.json")
    audit = evidence.optional("independent-audit/AUDIT.json")
    jobs = [summarize_job(evidence, name) for name in NAMES]
    totals = {key: summation([row["work"] for row in jobs], key) for key in
              (*EXPECTED, "feedback_generations", "ineligible_feedback", "complete_response_generations",
               "terminal_teacher_forwards", "predictor_head_chunks")}
    work_checks = {key: {"actual": totals[key], "expected": value, "passed": totals[key] == value}
                   for key, value in EXPECTED.items()}
    complete = (run is not None and run["status"] == "completed" and comparison is not None
                and phases is not None and all(job["status"] == "completed" for job in jobs)
                and all(check["passed"] for check in work_checks.values()) and not evidence.missing
                and audit is not None and audit["status"] == "passed" and audit["failure_count"] == 0)
    original_clock = read(clock)
    original_epoch = original_clock["started_epoch"]
    end = run.get("ended_epoch", time.time()) if run else time.time()
    independent_audit = None
    if audit is not None:
        independent_audit = {
            "path": str(evidence.root / "independent-audit/AUDIT.json"),
            **{key: audit[key] for key in ("status", "checks", "failure_count", "seconds", "started_epoch",
                                          "ended_epoch", "independence", "audit_code_sha256",
                                          "full_check_sha256", "qualified_plan_sha256")},
            "elapsed_from_original_stage_a_clock_seconds": audit["ended_epoch"] - original_epoch,
            "cost_scope": "Additional CPU audit after the native controller ended; excluded from native pair, "
                          "RUN elapsed and worker sums. It is not new GPU experiment work.",
        }
    prior = [{"path": str(path), "receipt": read(path)} for path in prior_attempts]
    scientific = []
    for filename in ("ORIGINAL_PATH_PARITY.json", "COMPARE_serial-b.json",
                     "COMPARE_concurrent-a.json", "COMPARE_concurrent-b.json"):
        value = evidence.optional(filename)
        scientific.append({"path": str(evidence.root / filename), "result": value})
        complete = complete and value is not None
    timing_checks = {}
    if comparison:
        serial, concurrent = comparison["serial_pair_seconds"], comparison["concurrent_pair_seconds"]
        timing_checks = {"recomputed_reduction": 1 - concurrent / serial,
                         "reported_reduction": comparison["completion_time_reduction"],
                         "arithmetic_matches": abs(1 - concurrent / serial - comparison["completion_time_reduction"]) < 1e-12,
                         "whole_pair_only_speed_gate": comparison["training_speed_is_a_gate"] is False}
        complete = complete and all(timing_checks[key] for key in
                                    ("arithmetic_matches", "whole_pair_only_speed_gate"))
    costs = {"schema": "ciod_full_colocation_cost_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
             **flat_costs(run, jobs, totals),
             "audit_complete": complete, "run": run, "plan": plan, "comparison": comparison,
             "phase_audits": phases, "scientific_comparisons": scientific, "jobs": jobs,
             "independent_cpu_audit": independent_audit,
             "actual_totals": totals, "work_checks": work_checks, "timing_checks": timing_checks,
             "original_stage_a_clock": {"path": str(clock), "started_epoch": original_epoch,
                                         "elapsed_at_attempt_end_seconds": end - original_epoch,
                                         "clock_reset": False},
             "phase_costs": {name: phase_costs(evidence.root / name / "phase_events.jsonl")
                             for name in ("serial-leases", "concurrent-leases")
                             if (evidence.root / name / "phase_events.jsonl").exists()},
             "prior_attempts": prior, "missing_artifacts": evidence.missing,
             "cost_rules": ["Worker elapsed sums and pair makespan are different quantities.",
                            "Teacher preparation is nested in feedback preparation; do not double-count.",
                            "Final evaluation elapsed includes loading and request timing; do not add those again.",
                            "Phase lease union includes CPU activity and is not GPU-active time.",
                            "Native graph-capture initialization forwards lack separate exact counters; startup elapsed remains charged.",
                            "One full A0 event per clone is a bounded scheduling test, not all Stage A recipes or eight-event throughput."]}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write(output / "COST_SUPPLEMENT.json", costs)
    status = {"status": "complete" if complete else "incomplete", "native_status": run.get("status") if run else None,
              "native_admission": comparison.get("status") if comparison else None,
              "missing_artifacts": evidence.missing, "report": str(output / "REPORT.md")}
    write(output / "STATUS.json", status)
    (output / "REPORT.md").write_text(render(costs))
    return status


def number(value, digits=3):
    return "unknown" if value is None else f"{value:,.{digits}f}"


def render(data):
    comparison, run = data["comparison"], data["run"] or {}
    if not data["audit_complete"]:
        conclusion = "The retained evidence is incomplete. No new scheduling admission is established by this report."
    elif comparison["status"] == "passed":
        conclusion = ("Two co-located complete events finished sooner with exact scientific agreement and the declared resource reserves. "
                      "This qualifies the tested pair; production admission of four workers still needs its own host/disk check.")
    else:
        conclusion = "This complete scheduling check did not admit two workers per card; the specific gate results are retained below."
    lines = ["# CIOD full-event co-location qualification", "", conclusion, "",
             f"Execution commit: `{run.get('execution_commit', 'unknown')}`. "
             f"Source plan commit: `{(data['plan'] or {}).get('source', {}).get('execution_commit', 'unknown')}`.", "",
             "Four disposable E4→E5 A0 clones run the same collection, training, predictor refit and quiet 64-request probe. "
             "The speed criterion is total two-worker completion time, including lease waits, startup and publication. "
             "Training-only speed is descriptive and is not a separate admission requirement.", ""]
    if comparison:
        lines += ["| Pair | Complete elapsed seconds |", "|---|---:|",
                  f"| Serial pair | {number(comparison['serial_pair_seconds'])} |",
                  f"| Concurrent pair | {number(comparison['concurrent_pair_seconds'])} |", "",
                  f"Total completion-time reduction: **{100 * comparison['completion_time_reduction']:.3f}%**. "
                  "This is one ordered serial/concurrent measurement, without an uncertainty interval or repeated timing trial.", "",
                  f"Exact correctness: `{comparison['correctness_passed']}`; resources: `{comparison['resources_passed']}`; "
                  f"shorter complete time: `{comparison['total_completion_time_improved']}`.", ""]
    lines += ["| Worker | Status | Elapsed s | Training s | Collection s | Startup s | Predictor before/after s | Publication s | Final probe elapsed s |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for job in data["jobs"]:
        cost = job["cost_seconds"]
        lines.append(f"| {job['name']} | {job['status']} | {number(job.get('elapsed_seconds'))} | "
                     f"{number(cost.get('training'))} | {number(cost.get('collection'))} | "
                     f"{number(cost.get('compiler_startup'))} | {number(cost.get('predictor_before'))}/"
                     f"{number(cost.get('predictor_after'))} | {number(cost.get('publication_and_offload'))} | "
                     f"{number(cost.get('final_evaluation_elapsed'))} |")
    lines += ["", "Component timers overlap and do not sum to pair elapsed. Full component, fit, native/request timing "
              "and lease-wait records are in COST_SUPPLEMENT.json.", "",
              "| Work across four clones | Recorded | Planned |", "|---|---:|---:|"]
    for key, expected in EXPECTED.items():
        lines.append(f"| {key.replace('_', ' ')} | {number(data['actual_totals'][key], 0)} | {expected:,} |")
    totals = data["actual_totals"]
    lines += ["", f"Actual saved feedback generations: **{number(totals['feedback_generations'], 0)}**, including "
              f"**{number(totals['ineligible_feedback'], 0)}** ineligible responses. Complete-response generations: "
              f"**{number(totals['complete_response_generations'], 0)}** (768 expected when every feedback response is eligible). "
              "No new generation warmups or parent E4 probe belong to this test. Incomplete attempts retain unknown work explicitly.", "",
              "Exact comparisons include native draft traces, canonical output/termination, captured BF16 feature tensors, "
              "training losses/anchors, model weights, Adam/RNG state and cumulative predictor data/coefficients. "
              "Only authenticated session/path identities and documented timing/memory fields are excluded.", ""]
    for row in data["scientific_comparisons"]:
        result = row["result"] or {}
        lines.append(f"- `{Path(row['path']).name}`: `{result.get('status', 'missing')}`, counts `{result.get('counts', {})}`.")
    lines += ["", "Quiet-phase proof is independently replayed from ordered lease logs: exclusive serving requires no "
              "active worker on either card; collection becomes shared only after an atomic downgrade; all final probes "
              "remain exclusive. The audit checks capacity, identities, release matching, queue fairness and empty final leases."]
    for phase in data["phase_audits"] or []:
        lines.append(f"- Capacity {phase['capacity']}: `{phase['status']}`, peak concurrent leases `{phase['maximum_active_by_gpu']}`.")
    audit = data["independent_cpu_audit"]
    if audit is not None:
        lines += ["", f"The separate CPU audit `{audit['path']}` reports **{audit['checks']:,} checks, "
                  f"{audit['failure_count']:,} failures**, status `{audit['status']}`. It took "
                  f"**{number(audit['seconds'])} seconds** after the native controller ended. This audit cost is "
                  f"separate from the native RUN elapsed **{number(data['wall_seconds'])} seconds**, both pair "
                  "timings and the summed worker time. Its code identity and PLAN/COMPARISON content bindings "
                  "are preserved in COST_SUPPLEMENT.json; it adds no experiment generations or optimizer steps."]
    if comparison:
        resource = comparison["resources"]
        lines += ["", f"Minimum GPU headroom: {number(resource['minimum_gpu_free_mib'], 0)} MiB; "
                  f"minimum host available: {number(resource['minimum_host_available_bytes'] / 1e9)} GB. "
                  "Samples are spaced 0.5 seconds and can miss transients; event allocator peaks remain recorded. "
                  "The 400 GB disk reserve remains a runtime gate."]
    clock = data["original_stage_a_clock"]
    lines += ["", f"The Stage A clock remains `{clock['started_epoch']}`; elapsed at this attempt's end/snapshot is "
              f"{number(clock['elapsed_at_attempt_end_seconds'] / 3600)} hours. This is additional qualification work, "
              "not a replacement for earlier failed startup, ON/OFF or tiny co-location costs.", "",
              f"Current attempt status: `{run.get('status', 'unknown')}`; error: `{run.get('error')}`; "
              f"cleanup errors: `{run.get('cleanup_errors', [])}`."]
    for prior in data["prior_attempts"]:
        receipt = prior["receipt"]
        lines.append(f"- Retained prior attempt `{prior['path']}`: status `{receipt.get('status', 'authorization/context')}`, "
                     f"elapsed `{receipt.get('elapsed_seconds', receipt.get('wall_seconds', 'not recorded'))}`, "
                     f"error `{receipt.get('error')}`. "
                     "Its receipt is preserved separately; it is not counted as zero or silently replaced.")
    lines += ["", "A gain here concerns the tested full A0 event and these fixed inputs. It does not establish every "
              "recipe's memory safety or the complete eight-event campaign speedup. CPU startup cache order and phase "
              "contention remain part of this one comparison; no result-driven retries are justified.", ""]
    if data["missing_artifacts"]:
        lines += ["Missing retained artifacts:", "", *[f"- `{path}`" for path in data["missing_artifacts"]], ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "remote-root", "clock", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prior-attempt", type=Path, action="append", default=[])
    arguments = parser.parse_args()
    status = build(arguments.input, arguments.remote_root, arguments.clock, arguments.output, arguments.prior_attempt)
    print(json.dumps(status))


if __name__ == "__main__":
    main()
