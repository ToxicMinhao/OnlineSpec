"""Exact full-event correctness checks, separate from throughput admission.

The ordinary observer checker already compares checkpoints, Adam/RNG state,
presentations and cumulative predictor observations. This supplement additionally
checks collection tensors, native verification traces and the final quiet probe.
"""

from copy import deepcopy
import json
from pathlib import Path

import torch

from graduate.storage import write_json
from .accounting import audit_event
from .checks import completed_job, compare_observer, compare_tree, event_records, normalize_history, read_json


def without(value, fields):
    return {key: item for key, item in value.items() if key not in fields}


def configuration_contract(configuration):
    result = deepcopy(configuration)
    result["online"] = without(result["online"], {"output_dir", "resume_from"})
    return result


def audit_phase_log(path, capacity):
    """Independently replay leases; successful timing requires a quiet probe.

    File order is the synchronization order because every producer appends under
    the coordinator's lock. Wall-clock measurements do not decide ordering.
    """
    failures, waiting, active, seen = [], {}, {}, set()
    counts = {name: 0 for name in ("requested", "granted", "downgraded_to_shared", "released")}
    maximum_by_gpu = {}
    identity_fields = ("token", "worker_id", "pid", "process_group", "gpu", "sequence", "requested_epoch")
    last_sequence = 0
    try:
        if capacity not in (1, 2):
            raise ValueError("Phase capacity must be one or two workers per GPU")
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        if not rows:
            raise ValueError("Phase log contains no completed work")
        for index, row in enumerate(rows):
            action, token = row["action"], row["token"]
            location = f"phase[{index}].{action}"

            def require(condition, reason):
                if not condition:
                    failures.append({"path": location, "reason": reason})

            if action == "requested":
                require(token not in seen, "Lease token was reused")
                require(row["sequence"] == last_sequence + 1, "Request sequence is not consecutive")
                require(row["phase"] in ("serving", "training"), "Unknown requested phase")
                require(not any(item["worker_id"] == row["worker_id"]
                                for item in [*waiting.values(), *active.values()]),
                        "Worker requested while another lease remained open")
                last_sequence = row["sequence"]
                waiting[token] = row
                seen.add(token)
            elif action == "granted":
                requested = waiting.pop(token, None)
                require(requested is not None, "Grant has no matching request")
                if requested is not None:
                    require(all(row[key] == requested[key] for key in (*identity_fields, "phase")),
                            "Grant changed its request identity")
                if row["phase"] == "serving":
                    require(not active, "Exclusive serving overlapped active GPU work")
                else:
                    require(row["phase"] == "training", "Unknown granted phase")
                    require(not any(item["phase"] == "serving" for item in active.values()),
                            "Shared work overlapped exclusive serving")
                require(not any(item["phase"] == "serving" and item["sequence"] < row["sequence"]
                                for item in waiting.values()), "Grant jumped a queued exclusive phase")
                require(token not in active, "Lease was granted twice")
                active[token] = row
                occupancy = sum(item["gpu"] == row["gpu"] for item in active.values())
                require(occupancy <= capacity, "Per-GPU capacity exceeded")
                maximum_by_gpu[row["gpu"]] = max(maximum_by_gpu.get(row["gpu"], 0), occupancy)
            elif action == "downgraded_to_shared":
                previous = active.get(token)
                require(previous is not None and len(active) == 1 and previous["phase"] == "serving",
                        "Downgrade did not own the sole exclusive lease")
                require(row["phase"] == "training" and row["previous_phase"] == "serving",
                        "Invalid downgrade direction")
                if previous is not None:
                    require(all(row[key] == previous[key] for key in identity_fields),
                            "Downgrade changed its lease identity")
                    active[token] = row
            elif action == "released":
                previous = active.pop(token, None)
                require(previous is not None, "Release has no matching grant")
                if previous is not None:
                    require(all(row[key] == previous[key] for key in (*identity_fields, "phase")),
                            "Release changed its active identity")
            else:
                require(False, "Failed, cancelled, stopped or unknown phase is not a successful qualification")
            if action in counts:
                counts[action] += 1
        if active or waiting:
            failures.append({"path": "phase.terminal", "reason": "Active or waiting leases remain",
                             "active": sorted(active), "waiting": sorted(waiting)})
    except Exception as error:
        failures.append({"path": "phase.log", "reason": f"{type(error).__name__}: {error}"})
    return {"status": "failed" if failures else "passed", "path": str(path), "capacity": capacity,
            "counts": counts, "maximum_active_by_gpu": maximum_by_gpu, "failures": failures}


def compare_feedback(reference, candidate, report):
    """Compare all consumed outputs, not merely the 128 eligible manifest rows."""
    failures, counts = report["failures"], report["counts"]
    checkpoints = [Path(job["final_draft"]) for job in (reference, candidate)]
    details = [event_records(checkpoint) for checkpoint in checkpoints]
    outcomes = [read_json(detail[1]["outcomes_path"]) for detail in details]
    identities = [detail[2] for detail in details]
    compare_tree([row["request_id"] for row in outcomes[0]], [row["request_id"] for row in outcomes[1]],
                 "feedback.source_order", failures, counts)
    report["feedback_generations"] = [len(rows) for rows in outcomes]
    report["feedback_packets_compared"] = 0
    for index, (left, right) in enumerate(zip(*outcomes)):
        compare_tree(without(left, {"generation_path", "preparation_path", "collection_seconds",
                                   "feedback_preparation_seconds"}),
                     without(right, {"generation_path", "preparation_path", "collection_seconds",
                                    "feedback_preparation_seconds"}),
                     f"feedback.{index}.outcome", failures, counts)
        generation_paths = [Path(row["generation_path"]) for row in (left, right)]
        generations = [without(read_json(path), {"collection_seconds", "native_generation_seconds"})
                       for path in generation_paths]
        compare_tree(*generations, f"feedback.{index}.generation", failures, counts)
        preparation = [without(read_json(row["preparation_path"]),
                               {"teacher_preparation_seconds", "peak_cuda_bytes"})
                       for row in (left, right)]
        compare_tree(*preparation, f"feedback.{index}.preparation", failures, counts)
        responses = [read_json(path.parent / "response.json") for path in generation_paths]
        response_contracts = []
        for response, identity in zip(responses, identities):
            # event_records has already authenticated session:source-ID bindings.
            response_contracts.append(normalize_history(without(response, {"session_id"}), identity))
        compare_tree(*response_contracts, f"feedback.{index}.response", failures, counts)

        # Native raw blocks retain graph choices and full verification posterior
        # positions, including proposals beyond the accepted output prefix.
        native = [without(read_json(checkpoint.parent / "native" /
                                    f"{response['request_index']:06d}.json"), {"peak_cuda_bytes"})
                  for checkpoint, response in zip(checkpoints, responses)]
        compare_tree(*native, f"feedback.{index}.native", failures, counts)

        packets = [torch.load(path.parent / "features.pt", map_location="cpu", weights_only=True, mmap=True)
                   for path in generation_paths]
        packets = [normalize_history(packet, identity) for packet, identity in zip(packets, identities)]
        compare_tree(*packets, f"feedback.{index}.features", failures, counts)
        report["feedback_packets_compared"] += 1
        del packets


def compare_final_probe(reference, candidate, report):
    """Check exactly one canonical 64-request execution, including full traces."""
    failures, counts = report["failures"], report["counts"]
    results = [read_json(job["final_evaluation_path"]) for job in (reference, candidate)]
    records = []
    for label, job, result in zip(("reference", "candidate"), (reference, candidate), results):
        expected = {"status": "completed", "metrics_valid": True, "planned_executions": 64,
                    "valid_executions": 64, "invalid_executions": 0,
                    "failed_executions": 0, "unattempted_executions": 0,
                    "checkpoint": job["final_draft"]}
        compare_tree({key: result[key] for key in expected}, expected,
                     f"evaluation.{label}.completion", failures, counts)
        rows = read_json(result["records_path"])
        compare_tree(len(rows), 64, f"evaluation.{label}.record_count", failures, counts)
        compare_tree([row["request_ordinal"] for row in rows], list(range(64)),
                     f"evaluation.{label}.request_order", failures, counts)
        compare_tree([row["repeat"] for row in rows], [1] * 64,
                     f"evaluation.{label}.repeats", failures, counts)
        compare_tree(len({row["record_id"] for row in rows}), 64,
                     f"evaluation.{label}.unique_requests", failures, counts)
        records.append(rows)
    compare_tree(results[0]["runtime"], results[1]["runtime"], "evaluation.runtime", failures, counts)
    references = [read_json(result["references_path"]) for result in results]
    compare_tree(*references,
                 "evaluation.canonical_references", failures, counts)
    for index, (left, right) in enumerate(zip(*records)):
        compare_tree(without(left, {"request_seconds", "native_generation_seconds", "raw_path"}),
                     without(right, {"request_seconds", "native_generation_seconds", "raw_path"}),
                     f"evaluation.{index}.record", failures, counts)
        raw = [read_json(row["raw_path"]) for row in (left, right)]
        for label, row, actual, job, canonical in zip(("reference", "candidate"), (left, right), raw,
                                                     (reference, candidate), references):
            compare_tree(actual["checkpoint"], job["final_draft"],
                         f"evaluation.{index}.{label}.checkpoint", failures, counts)
            compare_tree((row["valid"], row["validation_errors"]), (True, []),
                         f"evaluation.{index}.{label}.validity", failures, counts)
            fields = ("record_id", "prompt_ids", "response_ids", "finish_reason")
            compare_tree({key: actual[key] for key in fields},
                         {key: canonical[row["record_id"]][key] for key in fields},
                         f"evaluation.{index}.{label}.canonical", failures, counts)
        compare_tree(without(raw[0], {"checkpoint", "request_seconds", "native_generation_seconds"}),
                     without(raw[1], {"checkpoint", "request_seconds", "native_generation_seconds"}),
                     f"evaluation.{index}.raw", failures, counts)
    report["evaluation_requests_compared"] = min(len(rows) for rows in records)


def compare_full_events(reference_receipt, other_receipt, output):
    """Write exact correctness evidence; never make or relax a speed decision."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "criterion": "exact", "scope": "complete E4-to-E5 event",
              "reference_receipt": str(reference_receipt), "other_receipt": str(other_receipt),
              "counts": {"tensors": 0, "scalars": 0, "scalar_mismatches": 0}, "failures": [],
              "excluded_fields": ["verified session identities and artifact locations",
                                  "collection, preparation, fit, readout and serving timings",
                                  "peak memory; compared separately by the resource admission"]}
    write_json(output, report)
    try:
        jobs = [completed_job(path) for path in (reference_receipt, other_receipt)]
        for label, job in zip(("reference", "candidate"), jobs):
            event = audit_event(Path(job["final_draft"]).parent / "result.json",
                                passes=2, learning_rate=3e-4)
            compare_tree(event["event"], 5, f"{label}.event", report["failures"], report["counts"])
            compare_tree(event["starting_optimizer_steps"], 512, f"{label}.starting_steps",
                         report["failures"], report["counts"])
            compare_tree(event["starting_presentations"], 1024, f"{label}.starting_presentations",
                         report["failures"], report["counts"])
        state_output = output.with_name(output.stem + "_state.json")
        core = compare_observer(reference_receipt, other_receipt, state_output)
        report["state_report"] = str(state_output)
        report["failures"].extend(core["failures"])
        for key, value in core["counts"].items():
            report["counts"][key] += value
        # Check configuration too. Only each clone's output and resume locators
        # are operational differences; scientific/serving settings must match.
        states = [torch.load(Path(job["final_draft"]) / "recovery.pt", map_location="cpu",
                             weights_only=True, mmap=True) for job in jobs]
        compare_tree(configuration_contract(states[0]["configuration"]),
                     configuration_contract(states[1]["configuration"]),
                     "configuration", report["failures"], report["counts"])
        del states
        compare_feedback(*jobs, report)
        compare_final_probe(*jobs, report)
        report["status"] = "failed" if report["failures"] else "passed"
    except Exception as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
    write_json(output, report)
    return report
