"""Evaluate one published draft without collecting feedback or changing training."""

from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import time

from graduate.feedback.requests import serialize_requests
from graduate.serving.engine import load_generator
from graduate.storage import write_json


REFERENCE_COMPARISON_FIELDS = (
    "canonical_match", "reference_tokens_match", "reference_termination_match",
    "reference_output_tokens", "first_difference", "mismatch_positions",
    "comparison_classification", "reference_policy", "reference_warnings",
)


def check_reference_policy(reference_policy):
    if reference_policy not in ("exact", "record"):
        raise ValueError("reference_policy must be 'exact' or 'record'.")


def reference_input_errors(prepared_requests, references):
    """Reference identity and prompt binding remain mandatory under both policies."""
    errors = []
    if not isinstance(references, dict):
        return ["References must be a mapping of request identities to canonical records."]
    if set(references) != {request.record_id for request, _ in prepared_requests}:
        errors.append("Reference request identities differ from the evaluation panel.")
    for request, prompt in prepared_requests:
        reference = references.get(request.record_id)
        if not isinstance(reference, dict):
            errors.append(f"Reference record is missing for {request.record_id}.")
            continue
        if (reference.get("record_id") != request.record_id
                or reference.get("prompt_ids") != prompt):
            errors.append(f"Reference input differs for {request.record_id}.")
        response = reference.get("response_ids")
        if (not isinstance(response, list) or not response
                or any(type(token) is not int or token < 0 for token in response)
                or reference.get("finish_reason") not in ("eos", "length")):
            errors.append(f"Reference output is incomplete for {request.record_id}.")
    return errors


def compare_reference(response_ids, finish_reason, reference, *, reference_policy="exact"):
    """Describe agreement without assigning a numerical cause to any difference.

    This helper changes no generated output or retained reference. Callers save
    its errors and the original output before enforcing the selected policy.
    """
    check_reference_policy(reference_policy)
    comparison = {name: None for name in REFERENCE_COMPARISON_FIELDS}
    comparison.update(reference_policy=reference_policy, reference_warnings=[],
                      comparison_classification="no_reference", validation_errors=[])
    if reference is None:
        return comparison
    expected = reference["response_ids"]
    common_length = min(len(response_ids), len(expected))
    differences = [index for index in range(common_length)
                   if response_ids[index] != expected[index]]
    different_length = len(response_ids) != len(expected)
    tokens_match = not differences and not different_length
    termination_match = finish_reason == reference["finish_reason"]
    warnings = []
    if not tokens_match:
        warnings.append("Output token IDs differ from the canonical reference.")
    if not termination_match:
        warnings.append("Termination differs from the canonical reference.")
    comparison.update(
        canonical_match=tokens_match and termination_match,
        reference_tokens_match=tokens_match,
        reference_termination_match=termination_match,
        reference_output_tokens=len(expected),
        first_difference=(differences[0] if differences else common_length if different_length else None),
        mismatch_positions=len(differences) + abs(len(response_ids) - len(expected)),
        comparison_classification="unclassified_difference" if warnings else "canonical_match",
        reference_warnings=warnings,
        validation_errors=list(warnings) if reference_policy == "exact" else [],
    )
    return comparison


def read_completed_records(config, prepared_requests, repeats, paths):
    """Import an explicitly supplied, structurally validated prefix of this panel.

    The experiment controller also seals these files and audits their original
    native observations. This check cannot reconstruct unsaved target scores.
    """
    if len(paths) > len(prepared_requests) * repeats or len(set(map(str, paths))) != len(paths):
        raise ValueError("Completed records must be a distinct prefix of the planned panel.")
    stops = json.loads((config.models.target / "generation_config.json").read_text())["eos_token_id"]
    stops = [stops] if isinstance(stops, int) else stops
    if not stops or any(type(token) is not int or token < 0 for token in stops):
        raise ValueError("Retained-record validation requires exact target EOS IDs.")
    completed = []
    for index, path in enumerate(paths):
        path = Path(path)
        payload = path.read_bytes()
        row = json.loads(payload)
        ordinal, repeat_index = divmod(index, repeats)
        request, prompt = prepared_requests[ordinal]
        if (row["checkpoint"] != str(config.models.draft) or row["record_id"] != request.record_id
                or row["prompt_ids"] != prompt or row["request_ordinal"] != ordinal
                or row["repeat"] != repeat_index + 1):
            raise ValueError(f"Completed record is not the bound checkpoint/panel prefix: {path}")
        response, trace = row["response_ids"], row["trace"]
        if (not response or any(type(token) is not int or token < 0 for token in response)
                or len(response) > config.serving.max_new_tokens
                or any(token in stops for token in response[:-1])):
            raise ValueError(f"Invalid retained output token sequence: {path}")
        eos = response[-1] in stops
        if not ((row["finish_reason"] == "eos" and eos)
                or (row["finish_reason"] == "length" and not eos
                    and len(response) == config.serving.max_new_tokens)):
            raise ValueError(f"Retained termination disagrees with EOS/output cap: {path}")
        offset = 0
        for block in trace:
            candidates = [block["anchor_token"], *block["draft_tokens"]]
            target = block["target_argmax"]
            if (len(candidates) != block["verify_size"] or len(target) != len(candidates)
                    or not 1 <= len(candidates) <= config.serving.block_size
                    or any(type(token) is not int or token < 0 for token in candidates + target)):
                raise ValueError(f"Malformed retained verification block: {path}")
            accepted = 0
            for draft_token, target_token in zip(candidates[1:], target):
                if draft_token != target_token:
                    break
                accepted += 1
            progress = min(accepted + 1, len(response) - 1 - offset)
            if (progress <= 0 or block["output_start"] != offset
                    or block["committed_progress"] != progress
                    or block["accepted_draft_tokens"] != min(accepted, progress)
                    or candidates[:progress] != response[offset:offset + progress]
                    or target[:progress] != response[offset + 1:offset + progress + 1]
                    or block["committed_tokens"] != target[:progress]):
                raise ValueError(f"Retained verification prefix/commit mismatch: {path}")
            offset += progress
        if (offset != len(response) - 1 or row["verification_calls"] != len(trace)
                or row["output_tokens"] != len(response)
                or row["accepted_draft_tokens"] != sum(block["accepted_draft_tokens"] for block in trace)
                or row["committed_progress"] != offset):
            raise ValueError(f"Retained verification coverage/count mismatch: {path}")
        native, outer = row["native_generation_seconds"], row["request_seconds"]
        if not (isinstance(native, (int, float)) and isinstance(outer, (int, float))
                and math.isfinite(native) and math.isfinite(outer) and 0 < native <= outer):
            raise ValueError(f"Retained native/outer timing is invalid: {path}")
        completed.append({**row, "reused_from": str(path),
                          "reused_sha256": hashlib.sha256(payload).hexdigest()})
    return completed


def evaluate_checkpoint(config, prepared_requests, output_dir, *, references=None, generator=None,
                        reference_policy="exact", completed_records=None):
    """Compare canonical outputs and enforce exact same-checkpoint repeats.

    The first execution supplies a reference when none was retained. These are
    native speculative-verifier references, not independent target-only outputs.
    The caller parks training state and preserves its RNG around this function.
    A supplied engine is borrowed; its caller owns startup, shutdown and their costs.
    The opt-in record policy reports cross-reference differences without failing
    them. Native decoding checks and same-checkpoint repeat checks are unchanged.
    """
    check_reference_policy(reference_policy)
    owns_engine = generator is None
    started = time.perf_counter()
    output_dir.mkdir(parents=True)
    repeats = config.evaluation.repeats
    establish_references = references is None
    references = {} if establish_references else references
    requests, records = [], []
    completed_paths = list(completed_records or [])
    report = {
        "checkpoint": str(config.models.draft),
        "planned_executions": len(prepared_requests) * repeats,
        "references_path": str(output_dir / "references.json"),
        "requests_path": str(output_dir / "requests.json"),
        "records_path": str(output_dir / "records.json"),
        "failed_executions": 0, "loading_seconds": None if owns_engine else 0.0,
        "engine_ownership": "evaluation" if owns_engine else "caller; see event serving costs",
        "peak_scope": "engine lifetime, including prior requests if borrowed",
        "latency_scope": "wall time around generator.generate, including local trace, IPC and disk work",
        "native_latency_scope": "elapsed synchronous engine.generate API time; excludes surrounding trace RPC/file work",
        "reference_scope": "agreement with the first native speculative execution; not target-only",
        "reference_policy": reference_policy,
        "completed_records": [str(path) for path in completed_paths],
        "reuse_scope": "Retained row timings describe their original executions; elapsed and peak describe this invocation.",
    }
    write_json(output_dir / "inputs.json", {
        "configuration": config.model_dump(mode="json"),
        "requests": serialize_requests(prepared_requests),
        "establish_references": establish_references,
        "reference_policy": reference_policy,
        "completed_records": [str(path) for path in completed_paths],
    })

    def save_report(status, error=None):
        report["status"] = status
        report["valid_executions"] = sum(row["valid"] for row in records)
        report["invalid_executions"] = len(records) - report["valid_executions"]
        report["reference_mismatches"] = sum(row["canonical_match"] is False for row in records)
        report["reused_executions"] = sum(row["measurement_origin"] == "retained_execution" for row in records)
        report["new_executions"] = len(records) - report["reused_executions"]
        report["unattempted_executions"] = (report["planned_executions"]
                                             - len(records) - report["failed_executions"])
        report["elapsed_seconds"] = time.perf_counter() - started
        report["metrics_valid"] = status == "completed"
        if error is not None:
            report["error"] = {"type": type(error).__name__, "message": str(error)}
        # Incomplete/invalid measurements remain visible, without a gain claim
        # computed by silently excluding their requests.
        report["totals"] = None
        if report["metrics_valid"]:
            report["totals"] = {
                name: sum(request[name] for request in requests)
                for name in ("verification_calls", "accepted_draft_tokens", "output_tokens",
                             "committed_progress", "mean_request_seconds")
            }
            report["repeat_seconds"] = [
                sum(row["request_seconds"] for row in records if row["repeat"] == repeat)
                for repeat in range(1, repeats + 1)
            ]
            native_times = [request["mean_native_generation_seconds"] for request in requests]
            report["totals"]["mean_native_generation_seconds"] = (
                sum(native_times) if all(value is not None for value in native_times) else None
            )
            report["repeat_native_seconds"] = [
                sum(row["native_generation_seconds"] for row in records if row["repeat"] == repeat)
                for repeat in range(1, repeats + 1)
            ] if all(row["native_generation_seconds"] is not None for row in records) else None
        # Detailed tables have one owner; higher-level reports retain these paths.
        # Write them first so even a failure summary has readable evidence.
        write_json(output_dir / "references.json", references)
        write_json(output_dir / "requests.json", requests)
        write_json(output_dir / "records.json", records)
        write_json(output_dir / "result.json", report)
        return report

    if not establish_references:
        errors = reference_input_errors(prepared_requests, references)
        if errors:
            error = ValueError(" ".join(errors))
            save_report("invalid_references", error)
            raise error

    completed = []
    if completed_paths:
        try:
            if establish_references:
                raise ValueError("Completed-record reuse requires the retained canonical references.")
            completed = read_completed_records(config, prepared_requests, repeats, completed_paths)
        except Exception as error:
            save_report("invalid_completed_records", error)
            raise

    if owns_engine:
        loading_started = time.perf_counter()
        try:
            generator = load_generator(config, output_dir / "native")
        except Exception as error:
            report["loading_seconds"] = time.perf_counter() - loading_started
            save_report("loading_failed", error)
            raise
        report["loading_seconds"] = time.perf_counter() - loading_started
    # Borrowing must not close the engine needed by the following collection.
    with generator if owns_engine else nullcontext(generator):
        for ordinal, (request, prompt) in enumerate(prepared_requests):
            request_rows = []
            first_response_ids = None
            for repeat in range(1, repeats + 1):
                execution_index = ordinal * repeats + repeat - 1
                if execution_index < len(completed):
                    retained = completed[execution_index]
                    row = {name: retained[name] for name in (
                        "record_id", "request_ordinal", "repeat", "checkpoint", "prompt_ids", "response_ids",
                        "finish_reason", "output_tokens", "verification_calls", "accepted_draft_tokens",
                        "committed_progress", "trace", "request_seconds", "native_generation_seconds",
                        "reused_from", "reused_sha256",
                    )}
                    row["measurement_origin"] = "retained_execution"
                else:
                    request_started = time.perf_counter()
                    try:
                        generated = generator.generate(prompt, capture=False)
                    except Exception as error:
                        report["failed_executions"] += 1
                        report["failed_attempt"] = {
                            "record_id": request.record_id, "repeat": repeat,
                            "request_seconds": time.perf_counter() - request_started,
                            "completion": "unknown; inspect retained native records",
                        }
                        save_report("execution_failed", error)
                        raise
                    request_seconds = time.perf_counter() - request_started
                    row = {
                        "record_id": request.record_id, "request_ordinal": ordinal, "repeat": repeat,
                        "checkpoint": str(config.models.draft), "prompt_ids": prompt,
                        "response_ids": generated.response_ids, "finish_reason": generated.finish_reason,
                        "output_tokens": len(generated.response_ids), "verification_calls": len(generated.trace),
                        "accepted_draft_tokens": sum(block["accepted_draft_tokens"] for block in generated.trace),
                        "committed_progress": sum(block["committed_progress"] for block in generated.trace),
                        "trace": generated.trace, "request_seconds": request_seconds,
                        "native_generation_seconds": getattr(generated, "native_generation_seconds", None),
                        "measurement_origin": "new_execution",
                    }
                # Raw completed observations survive even when the following
                # canonical or repeat-count check rejects this execution.
                raw_path = output_dir / "raw" / f"{ordinal:04d}-{repeat:02d}.json"
                write_json(raw_path, row)
                reference = references.get(request.record_id)
                establishing = establish_references and repeat == 1
                if establishing:
                    reference = {"response_ids": list(generated.response_ids),
                                 "finish_reason": generated.finish_reason}
                row.update(compare_reference(row["response_ids"], row["finish_reason"], reference,
                                             reference_policy=reference_policy))
                if establishing:
                    row["comparison_classification"] = "reference_established"
                errors = row["validation_errors"]
                if request_rows:
                    if tuple(row["response_ids"]) != first_response_ids:
                        errors.append("Output token IDs differ between repeats of this checkpoint.")
                    if row["finish_reason"] != request_rows[0]["finish_reason"]:
                        errors.append("Termination differs between repeats of this checkpoint.")
                    for name in ("verification_calls", "accepted_draft_tokens", "committed_progress"):
                        if row[name] != request_rows[0][name]:
                            errors.append(f"{name} differs between repeats of this checkpoint.")
                else:
                    first_response_ids = tuple(row["response_ids"])
                row.update(valid=not errors, raw_path=str(raw_path))
                write_json(raw_path, row)
                # Tokens and traces stay in the raw record. The repeat table
                # carries only measurement/validity fields needed for reporting.
                row = {name: value for name, value in row.items()
                       if name not in ("checkpoint", "prompt_ids", "response_ids", "trace")}
                records.append(row)
                if errors:
                    error = ValueError(f"{request.record_id}, repeat {repeat}: {' '.join(errors)}")
                    save_report("validation_failed", error)
                    raise error
                if establish_references and repeat == 1:
                    references[request.record_id] = {
                        "record_id": request.record_id, "prompt_ids": list(prompt),
                        "response_ids": list(generated.response_ids), "finish_reason": generated.finish_reason,
                        "source_checkpoint": str(config.models.draft),
                    }
                    write_json(output_dir / "references.json", references)
                request_rows.append(row)

            first = request_rows[0]
            calls = first["verification_calls"]
            native_times = [row["native_generation_seconds"] for row in request_rows]
            requests.append({
                "record_id": request.record_id,
                **{name: first[name] for name in ("verification_calls", "accepted_draft_tokens",
                                                "output_tokens", "committed_progress", "finish_reason")},
                **{name: first[name] for name in REFERENCE_COMPARISON_FIELDS},
                "reused_executions": sum(row["measurement_origin"] == "retained_execution" for row in request_rows),
                "new_executions": sum(row["measurement_origin"] == "new_execution" for row in request_rows),
                "accepted_draft_tokens_per_call": first["accepted_draft_tokens"] / calls if calls else None,
                "output_progress_per_call": first["output_tokens"] / calls if calls else None,
                "mean_request_seconds": sum(row["request_seconds"] for row in request_rows) / repeats,
                "mean_native_generation_seconds": (
                    sum(native_times) / repeats if all(value is not None for value in native_times) else None
                ),
            })
        report["runtime"] = dict(generator.runtime)
        report["peak_cuda_bytes"] = generator.peak_cuda_bytes
        # A shutdown failure must not lose already completed, validated rows.
        if owns_engine:
            save_report("awaiting_shutdown")
    return save_report("completed")
