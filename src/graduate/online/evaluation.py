"""Evaluate one published draft without collecting feedback or changing training."""

from contextlib import nullcontext
import time

from graduate.feedback.requests import serialize_requests
from graduate.serving.engine import load_generator
from graduate.storage import write_json


def evaluate_checkpoint(config, prepared_requests, output_dir, *, references=None, generator=None):
    """Check exact canonical outputs and repeat-stable counts on separate inputs.

    The first execution supplies a reference when none was retained. These are
    native speculative-verifier references, not independent target-only outputs.
    The caller parks training state and preserves its RNG around this function.
    A supplied engine is borrowed; its caller owns startup, shutdown and their costs.
    """
    owns_engine = generator is None
    started = time.perf_counter()
    output_dir.mkdir(parents=True)
    repeats = config.evaluation.repeats
    establish_references = references is None
    references = {} if establish_references else references
    requests, records = [], []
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
        "reference_scope": "exact agreement with the first native speculative execution; not target-only",
    }
    write_json(output_dir / "inputs.json", {
        "configuration": config.model_dump(mode="json"),
        "requests": serialize_requests(prepared_requests),
        "establish_references": establish_references,
    })

    def save_report(status, error=None):
        report["status"] = status
        report["valid_executions"] = sum(row["valid"] for row in records)
        report["invalid_executions"] = len(records) - report["valid_executions"]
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
        errors = []
        if set(references) != {request.record_id for request, _ in prepared_requests}:
            errors.append("Reference request identities differ from the evaluation panel.")
        for request, prompt in prepared_requests:
            reference = references.get(request.record_id)
            if reference is not None and (reference.get("record_id") != request.record_id
                                           or reference.get("prompt_ids") != prompt):
                errors.append(f"Reference input differs for {request.record_id}.")
        if errors:
            error = ValueError(" ".join(errors))
            save_report("invalid_references", error)
            raise error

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
            for repeat in range(1, repeats + 1):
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
                }
                # Raw completed observations survive even when the following
                # canonical or repeat-count check rejects this execution.
                raw_path = output_dir / "raw" / f"{ordinal:04d}-{repeat:02d}.json"
                write_json(raw_path, row)
                errors = []
                reference = references.get(request.record_id)
                if reference is not None:
                    if row["response_ids"] != reference["response_ids"]:
                        errors.append("Output token IDs differ from the canonical reference.")
                    if row["finish_reason"] != reference["finish_reason"]:
                        errors.append("Termination differs from the canonical reference.")
                if request_rows and row["verification_calls"] != request_rows[0]["verification_calls"]:
                    errors.append("Verification counts differ between repeats of this checkpoint.")
                # Tokens and traces stay in the raw record. The repeat table
                # carries only measurement/validity fields needed for reporting.
                row = {name: value for name, value in row.items()
                       if name not in ("checkpoint", "prompt_ids", "response_ids", "trace")}
                row.update(raw_path=str(raw_path), valid=not errors, validation_errors=errors)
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
