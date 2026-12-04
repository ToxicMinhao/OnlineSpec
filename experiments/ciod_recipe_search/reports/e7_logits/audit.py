"""Independent, CPU-only audit of the two retained E4/E7 native replays.

No Graduate/SGLang module or production comparison helper is imported. Inputs
are copied native records plus the already captured vocabulary vectors; this
script performs no generation, training, model loading, or remote operation.
"""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


class Audit:
    def __init__(self):
        self.checks = []
        self.files = {}

    def check(self, name, passed, **details):
        self.checks.append({"name": name, "passed": bool(passed), **details})
        return bool(passed)

    def file(self, path):
        item = fingerprint(path)
        self.files[str(Path(path).resolve())] = item
        return item

    def read(self, path):
        self.file(path)
        return json.loads(Path(path).read_text())

    def bind_copy(self, local, original, manifest):
        copied = self.file(local)
        entries = [item for item in manifest["inputs"] if item["path"] == original]
        self.check(f"source/{original}/unique", len(entries) == 1)
        if len(entries) == 1:
            self.check(f"source/{original}/exact_bytes", all(
                copied[key] == entries[0][key] for key in ("bytes", "sha256")))


def inspect_trace(audit, label, record, native, prompt):
    """Derive every commit directly from raw proposals and target decisions."""
    response = record["response_ids"]
    blocks = native["raw_blocks"]
    audit.check(f"{label}/tokens", bool(response) and all(
        type(token) is int and token >= 0 for token in prompt + response))
    audit.check(f"{label}/native_response", response == native["response_ids"])
    audit.check(f"{label}/trace_count", len(record["trace"]) == len(blocks))
    audit.check(f"{label}/native_trace", native["trace"] == record["trace"])
    offset, accepted = 0, 0
    reconstructed = response[:1]
    expected_trace = []
    for index, block in enumerate(blocks):
        name = f"{label}/block/{index}"
        candidates, posterior = block["candidates"], block["posterior"]
        width = len(candidates)
        audit.check(f"{name}/width", width == 16 and len(posterior) == width)
        audit.check(f"{name}/integer_tokens", all(type(token) is int and token >= 0
                    for token in candidates + posterior))
        # The first failed proposal ends the accepted prefix. Its replacement
        # is emitted from the target row, even when no draft proposal survives.
        first_error = next((slot for slot in range(1, width)
                            if candidates[slot] != posterior[slot - 1]), width)
        audit.check(f"{name}/acceptance", block["progress"] == first_error)
        committed = min(first_error, len(response) - 1 - offset)
        audit.check(f"{name}/termination_clip", committed > 0 and
                    (committed == first_error or index == len(blocks) - 1))
        audit.check(f"{name}/positions", block["positions"] ==
                    list(range(len(prompt) + offset, len(prompt) + offset + width)))
        audit.check(f"{name}/canonical_inputs", candidates[:committed] ==
                    response[offset:offset + committed])
        audit.check(f"{name}/canonical_outputs", posterior[:committed] ==
                    response[offset + 1:offset + 1 + committed])
        accepted_here = min(first_error - 1, committed)
        expected_trace.append({
            "output_start": offset, "verify_size": width, "anchor_token": candidates[0],
            "draft_tokens": candidates[1:], "target_argmax": posterior,
            "accepted_draft_tokens": accepted_here, "committed_progress": committed,
            "committed_tokens": posterior[:committed],
        })
        reconstructed.extend(posterior[:committed])
        offset += committed
        accepted += accepted_here
    audit.check(f"{label}/all_normalized_trace_fields", record["trace"] == expected_trace)
    audit.check(f"{label}/complete_coverage", offset == len(response) - 1)
    audit.check(f"{label}/reconstruction", reconstructed == response)
    flags = native["target_graph_forward_flags"]
    prefills = native["prefill_forwards"]
    audit.check(f"{label}/prefill_count", type(prefills) is int and prefills > 0)
    audit.check(f"{label}/graph_flag_count", len(flags) == prefills + len(blocks))
    audit.check(f"{label}/block_graph_flags", flags[prefills:] ==
                [block["target_cuda_graph"] for block in blocks])
    metrics = {"output_tokens": len(response), "verification_calls": len(blocks),
               "accepted_draft_tokens": accepted, "committed_progress": offset}
    # Retained evaluation rows carry aggregate metrics; fresh generation rows
    # deliberately contain only the native trace and response.
    for key, value in metrics.items():
        if key in record:
            audit.check(f"{label}/{key}", record[key] == value)
    return metrics


def inspect_vector(audit, label, row, case_dir):
    import torch

    path = case_dir / Path(row["tensor_path"]).name
    audit.file(path)
    vector = torch.load(path, map_location="cpu", weights_only=True)
    audit.check(f"{label}/tensor", isinstance(vector, torch.Tensor))
    audit.check(f"{label}/shape", list(vector.shape) == row["shape"] == [151936])
    audit.check(f"{label}/dtype", str(vector.dtype) == row["dtype"])
    finite = bool(torch.isfinite(vector).all())
    audit.check(f"{label}/finite", finite and row["finite"] is True)
    if not finite:
        return vector
    argmax = int(vector.argmax())
    maximizers = (vector == vector.max()).nonzero().reshape(-1).tolist()
    audit.check(f"{label}/argmax", argmax == row["argmax"] == min(maximizers))
    audit.check(f"{label}/all_exact_maximizers", maximizers == row["maximizer_ids"])
    top_ids = row["top_ids"]
    values = vector[top_ids].tolist()
    audit.check(f"{label}/top_ids", len(top_ids) == len(set(top_ids)) == 8)
    audit.check(f"{label}/top_values", values == row["top_values"])
    audit.check(f"{label}/top_eight", values == vector.topk(8).values.tolist())
    audit.check(f"{label}/scores_311_369", row["rival_logits"] ==
                {str(token): float(vector[token]) for token in (311, 369)})
    audit.check(f"{label}/row_mapping", len(row["logit_positions"]) == len(row["positions"])
                and row["logit_positions"] == row["positions"]
                and row["logit_positions"][row["row"]] == row["position"] == 1450)
    return vector


def inspect_counters(audit, arm, capture, native):
    scopes = ("runner_forwards", "decode_capture_forwards", "prefill_body_forwards")
    counts = capture["counts"]
    audit.check(f"{arm}/counter_phases", set(counts) == {"startup", "request"})
    for phase in ("startup", "request"):
        audit.check(f"{arm}/{phase}/counter_roles", set(counts[phase]) == {"target", "draft"})
        for role in ("target", "draft"):
            rows = counts[phase][role]
            audit.check(f"{arm}/{phase}/{role}/counter_scopes", set(rows) == set(scopes))
            for scope in scopes:
                row = rows[scope]
                audit.check(f"{arm}/{phase}/{role}/{scope}", set(row) == {"attempted", "completed"}
                            and type(row["attempted"]) is int and type(row["completed"]) is int
                            and row["attempted"] == row["completed"] >= 0)
    target_calls = counts["request"]["target"]["runner_forwards"]["completed"]
    audit.check(f"{arm}/request_target_calls", target_calls ==
                native["prefill_forwards"] + len(native["raw_blocks"]))
    return {"counts": counts, "scopes": capture["counter_scopes"],
            "nonadditive": "API calls and capture-body callbacks overlap; no physical-forward total is inferred.",
            "expected_request_target_runner_calls": native["prefill_forwards"] + len(native["raw_blocks"])}


def inspect_case(audit, attempt, arm, manifest, run):
    directory = attempt / arm
    case = manifest["cases"][arm]
    original_dir = attempt / "retained" / arm
    for key in ("raw", "native"):
        audit.bind_copy(original_dir / f"{key}.json", case[key], manifest)
    retained = audit.read(original_dir / "raw.json")
    retained_native = audit.read(original_dir / "native.json")
    receipt = audit.read(directory / "receipt.json")
    generated = audit.read(directory / "generation.json")
    native = audit.read(directory / "native/000000.json")
    engine = audit.read(directory / "native/000000-engine.json")
    capture = audit.read(directory / "CAPTURE.json")
    config = audit.read(directory / "config.json")
    audit.check(f"{arm}/run_receipt", run["arms"][arm]["receipt"] == receipt)
    audit.check(f"{arm}/exit_code", run["arms"][arm]["exit_code"] == 0)
    audit.check(f"{arm}/completed", receipt["status"] == "completed")
    audit.check(f"{arm}/identity", receipt["arm"] == arm and
                receipt["checkpoint"] == case["checkpoint"] == config["models"]["draft"])
    audit.check(f"{arm}/source", receipt["execution_commit"] == manifest["execution_commit"])
    audit.check(f"{arm}/zero_optimizer_work", receipt["optimizer_steps"] == 0)
    audit.check(f"{arm}/one_generation", receipt["generation_attempts"] == receipt["completed_generations"] == 1)
    audit.check(f"{arm}/no_features", generated["capture"] is None)
    audit.check(f"{arm}/capture_armed_once", capture["armed"] is True and capture["absolute_position"] == 1450)
    audit.check(f"{arm}/no_capture_forwards", capture["extra_model_forwards"] == 0)
    prompt = retained["prompt_ids"]
    metrics = inspect_trace(audit, f"{arm}/fresh", generated, native, prompt)
    inspect_trace(audit, f"{arm}/retained", retained, retained_native, prompt)
    comparisons = {
        "response_ids": generated["response_ids"] == retained["response_ids"],
        "termination": generated["finish_reason"] == retained["finish_reason"],
        "trace": generated["trace"] == retained["trace"],
        "native_blocks": native["raw_blocks"] == retained_native["raw_blocks"],
        "prefill_forwards": native["prefill_forwards"] == retained_native["prefill_forwards"],
        "target_graph_flags": native["target_graph_forward_flags"] == retained_native["target_graph_forward_flags"],
    }
    for field, passed in comparisons.items():
        audit.check(f"{arm}/own_trajectory/{field}", passed)
    audit.check(f"{arm}/engine_tokens", engine["output_ids"] == generated["response_ids"])
    finish = engine["meta_info"]["finish_reason"]
    expected_finish = {"stop": "eos", "length": "length"}.get(finish["type"])
    audit.check(f"{arm}/engine_termination", expected_finish == generated["finish_reason"])
    response = generated["response_ids"]
    # Qwen3's stop ID is established in the retained request, not newly loaded
    # from model files. No target/model artifact is required for this audit.
    if generated["finish_reason"] == "eos":
        audit.check(f"{arm}/eos_boundary", response[-1] == retained["response_ids"][-1] == 151645
                    and 151645 not in response[:-1])
    else:
        audit.check(f"{arm}/length_boundary", len(response) == config["serving"]["max_new_tokens"])
    serving = config["serving"]
    audit.check(f"{arm}/serving_settings", all(serving[key] == value for key, value in {
        "runtime": "sglang", "context_limit": 4096, "block_size": 16,
        "max_new_tokens": 2048, "concurrency": 1, "greedy": True,
        "parameter_dtype": "bfloat16", "attention_backend": "fa3"}.items()))
    runtime = receipt["runtime"]
    audit.check(f"{arm}/runtime", all(runtime[key] == value for key, value in {
        "backend": "sglang_fa3", "sglang_version": "0.5.18",
        "draft_block_size": 16, "target_attention_backend": "fa3",
        "draft_attention_backend": "fa3"}.items()))
    observed = [block for block in native["raw_blocks"] if block["positions"][0] == 1450]
    audit.check(f"{arm}/observed_block_unique", len(observed) == 1)
    block = observed[0]
    audit.check(f"{arm}/observed_positions", block["positions"] == list(range(1450, 1466)))
    audit.check(f"{arm}/expected_capture_input", capture["expected_input_ids"] == block["candidates"])
    selected = [row for row in capture["rows"] if row["positions"] == block["positions"]
                and row["input_ids"] == block["candidates"] and row["row"] == 0]
    audit.check(f"{arm}/selected_row_unique", len(selected) == 1)
    audit.check(f"{arm}/selected_receipt", selected == receipt["selected_logit_rows"])
    vectors = {}
    for index, row in enumerate(capture["rows"]):
        vectors[row["tensor_path"]] = inspect_vector(audit, f"{arm}/vector/{index}", row, directory)
        audit.check(f"{arm}/vector/{index}/expected_input_flag", row["matches_expected_input_ids"] ==
                    (row["input_ids"] == capture["expected_input_ids"]))
    audit.check(f"{arm}/all_vectors_accounted", {path.name for path in directory.glob("LOGITS_*.pt")} ==
                {Path(row["tensor_path"]).name for row in capture["rows"]})
    native_reproduction = all(comparisons.values())
    row = selected[0] if len(selected) == 1 else None
    vector = vectors[row["tensor_path"]] if row is not None else None
    logit_binding = (row is not None and row["finite"] is True and
                     int(vector.argmax()) == row["argmax"] == block["posterior"][0])
    comparisons["target_logit_binding"] = logit_binding
    audit.check(f"{arm}/target_native_argmax_binding", logit_binding)
    audit.check(f"{arm}/agreement_receipt", comparisons == receipt["agreement"] and all(comparisons.values()))
    ledger = inspect_counters(audit, arm, capture, native)
    for field in ("loading_seconds", "native_generation_seconds", "elapsed_seconds"):
        audit.check(f"{arm}/{field}/finite_nonnegative", math.isfinite(receipt[field]) and receipt[field] >= 0)
    audit.check(f"{arm}/native_time_binding", generated["native_generation_seconds"] == receipt["native_generation_seconds"])
    audit.check(f"{arm}/wall_order", run["started_epoch"] <= receipt["started_epoch"] <=
                receipt["finished_epoch"] <= run["finished_epoch"])
    summary = {"native_reproduction_passed": native_reproduction,
               "native_reproduction_checks": {key: value for key, value in comparisons.items()
                                              if key != "target_logit_binding"},
               "logit_capture_passed": logit_binding,
               "prompt_tokens": len(prompt), **metrics, "finish_reason": generated["finish_reason"],
               "prefill_forwards": native["prefill_forwards"], "captured_rows": len(capture["rows"]),
               "observed_block": block, "selected_logit_row": row, "counter_ledger": ledger,
               "costs": {key: receipt[key] for key in ("loading_seconds", "native_generation_seconds",
                         "elapsed_seconds", "peak_cuda_bytes")}}
    return {"summary": summary, "prompt": prompt, "response": response, "config": config,
            "runtime": runtime, "row": row, "vector": vector}


def compare_cases(audit, cases):
    import torch

    left, right = cases["E4"], cases["E7"]
    audit.check("cross/prompts", left["prompt"] == right["prompt"])
    configs = [deepcopy(case["config"]) for case in (left, right)]
    for config in configs:
        del config["models"]["draft"]
    audit.check("cross/config_except_draft", configs[0] == configs[1])
    audit.check("cross/runtime", left["runtime"] == right["runtime"])
    blocks = [case["summary"]["observed_block"] for case in (left, right)]
    audit.check("cross/same_native_block_inputs", blocks[0]["candidates"] == blocks[1]["candidates"])
    audit.check("cross/same_native_block_positions", blocks[0]["positions"] ==
                blocks[1]["positions"] == list(range(1450, 1466)))
    outputs = [case["response"] for case in (left, right)]
    differences = [{"output_index": index,
                    "E4": outputs[0][index] if index < len(outputs[0]) else None,
                    "E7": outputs[1][index] if index < len(outputs[1]) else None}
                   for index in range(max(map(len, outputs)))
                   if (outputs[0][index] if index < len(outputs[0]) else None) !=
                      (outputs[1][index] if index < len(outputs[1]) else None)]
    first = differences[0]["output_index"] if differences else None
    result = {"output_differences": differences, "first_output_difference": first,
              "shared_output_prefix_tokens": first if first is not None else min(map(len, outputs)),
              "native_reproduction_passed": all(case["summary"]["native_reproduction_passed"]
                                                for case in cases.values()),
              "logit_capture_passed": all(case["summary"]["logit_capture_passed"]
                                         for case in cases.values())}
    if first is not None:
        audit.check("cross/first_difference_row_binding", len(left["prompt"]) + first - 1 == 1450)
    if left["vector"] is None or right["vector"] is None:
        result["scope"] = "Native trajectory comparison available; missing captured vectors prevent numerical interpretation."
        return result
    audit.check("cross/same_logit_dtype_shape", left["row"]["dtype"] == right["row"]["dtype"]
                and left["row"]["shape"] == right["row"]["shape"])
    if first is not None:
        audit.check("cross/divergent_tokens_match_selected_logits", all(
            case["response"][first] == int(case["vector"].argmax()) for case in (left, right)))
    native_vectors = [case["vector"] for case in (left, right)]
    delta = native_vectors[1].double() - native_vectors[0].double()
    finite = bool(torch.isfinite(delta).all())
    audit.check("cross/full_vector_difference_finite", finite)
    result.update({
        "exact_vector_equality": bool(torch.equal(*native_vectors)),
        "different_logit_coordinates": int((native_vectors[0] != native_vectors[1]).sum()),
        "maximum_absolute_logit_difference": float(delta.abs().max()) if finite else None,
        "logit_difference_l2": float(delta.norm()) if finite else None,
        "logit_summaries": {arm: {
            "argmax": int(case["vector"].argmax()),
            "exact_maximizer_ids": case["row"]["maximizer_ids"],
            "has_exact_maximum_tie": len(case["row"]["maximizer_ids"]) > 1,
            "score_311": float(case["vector"][311]), "score_369": float(case["vector"][369]),
            "score_311_minus_369": float(case["vector"][311].double() - case["vector"][369].double()),
        } for arm, case in cases.items()},
        "scope": "Native represented logits at the same current input block; no independent mathematical oracle or KV-tensor comparison.",
    })
    return result


def audit_attempt(attempt, audit):
    manifest = audit.read(attempt / "MANIFEST.json")
    run = audit.read(attempt / "RUN.json")
    audit.check("run/completed", run["status"] == "completed")
    audit.check("run/reproduction_passed", run["reproduction_passed"] is True)
    audit.check("run/checkpoint_unchanged_receipt", run["checkpoint_files_unchanged"] is True)
    audit.check("run/two_arms", set(run["arms"]) == set(manifest["cases"]) == {"E4", "E7"})
    audit.check("run/no_active_or_unattempted", not run.get("active") and not run.get("unattempted"))
    audit.check("run/bounded_work", manifest["generation_budget"] == 2 and
                manifest["optimizer_steps"] == manifest["extra_warmups"] == 0)
    audit.check("run/observation_position", manifest["observed_position"] == 1450)
    audit.check("run/retained_inputs", len(manifest["inputs"]) == 4 and
                len({item["path"] for item in manifest["inputs"]}) == 4)
    audit.check("run/checkpoint_identities", len(manifest["weights"]) == 2 and
                {item["path"] for item in manifest["weights"]} ==
                {case["checkpoint"] + "/model.safetensors" for case in manifest["cases"].values()})
    audit.check("run/disk_admission", manifest["disk_free_bytes"] >=
                400_000_000_000 + manifest["peak_writes_budget"])
    audit.check("run/original_clock_recorded", bool(manifest["original_clock"]))
    audit.check("run/quiet_admission_recorded", "parked_campaign_pids" in manifest["quiet_admission"]
                and "gpu_processes" in manifest["quiet_admission"] and bool(run["lease"]))
    cases = {}
    for arm in ("E4", "E7"):
        try:
            cases[arm] = inspect_case(audit, attempt, arm, manifest, run)
        except Exception as error:
            audit.check(f"{arm}/audit_exception", False, error=repr(error), traceback=traceback.format_exc())
    comparison = compare_cases(audit, cases) if set(cases) == {"E4", "E7"} else None
    return {
        "execution_commit": manifest["execution_commit"], "source": manifest["source"],
        "manifest_sha256": fingerprint(attempt / "MANIFEST.json")["sha256"],
        "run_sha256": fingerprint(attempt / "RUN.json")["sha256"],
        "original_clock": manifest["original_clock"], "physical_gpu": manifest["physical_gpu"],
        "arms": {arm: case["summary"] for arm, case in cases.items()}, "comparison": comparison,
        "native_checkpoint_hashes": manifest["weights"],
        "work": {"generation_attempts": sum(item["receipt"]["generation_attempts"] for item in run["arms"].values()),
                 "completed_generations": sum(item["receipt"]["completed_generations"] for item in run["arms"].values()),
                 "optimizer_steps": sum(item["receipt"]["optimizer_steps"] for item in run["arms"].values()),
                 "extra_generation_warmups": manifest["extra_warmups"],
                 "run_elapsed_seconds_including_queue": run["elapsed_seconds"]},
        "limitations": [
            "Checkpoint immutability is authenticated by the native before/after file-hash receipt; model bytes were not copied or independently rehashed on Fenrir.",
            "Quiet admission is recorded by the native coordinator and process inspection; this package alone does not replay the complete campaign phase history.",
            "Forward API counts and capture-body callback counts can overlap and are reported separately, never summed as physical forwards.",
            "The passive logit copies add diagnostic overhead; these request times are not serving benchmarks.",
            "The audit checks the native represented output, not a higher-precision oracle, the internal KV tensors, or a specific kernel cause.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    audit = Audit()
    report = {"status": "running", "attempt": str(arguments.attempt.resolve()),
              "audit_script": fingerprint(__file__), "new_gpu_work": 0,
              "production_comparison_helpers_called": 0}
    try:
        import torch
        torch.set_num_threads(1)
        report.update(audit_attempt(arguments.attempt.resolve(), audit))
    except Exception as error:
        audit.check("audit/unhandled_exception", False, error=repr(error), traceback=traceback.format_exc())
    failed = [item for item in audit.checks if not item["passed"]]
    report.update(status="failed" if failed else "passed", checks=len(audit.checks),
                  failures=len(failed), failed_checks=failed, elapsed_seconds=time.time() - started,
                  files=list(audit.files.values()))
    (arguments.output / "CHECKS.json").write_text(json.dumps(audit.checks, indent=2) + "\n")
    (arguments.output / "AUDIT.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "checks", "failures", "elapsed_seconds")}))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
