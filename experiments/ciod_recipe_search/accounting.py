"""Audit completed event receipts and retire only their consumed feature payloads.

The audits use compact JSON records. The explicit retirement operation additionally
opens recovery/features on CPU, records their schemas and byte identities, then
removes only features.pt. Draft exports, recovery, tokens and readouts stay intact.
"""

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time


def read_json(path):
    return json.loads(Path(path).read_text())


def resolve(path, base):
    path = Path(path)
    return path if path.is_absolute() else base / path


def expect(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, found {actual!r}")


def inventory(path, *, digest=False):
    path = Path(path)
    row = {"path": str(path), "bytes": path.stat().st_size}
    if not row["bytes"]:
        raise ValueError(f"Empty retained artifact: {path}")
    if digest:
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                sha.update(chunk)
        row["sha256"] = sha.hexdigest()
    return row


def audit_event(event_result_path, *, passes, learning_rate, responses_per_event=128):
    """Validate one complete event, including separately normalized presentations."""
    path = Path(event_result_path)
    event = read_json(path)
    expect(event["status"], "completed", "event status")
    recipe, training = event["recipe"], event["training"]
    expect(recipe, read_json(path.parent / "training_recipe.json"), "saved training recipe")
    expect(recipe["passes_per_event"], passes, "passes")
    expect(recipe["learning_rate"], learning_rate, "configured learning rate")
    expect(recipe["effective_learning_rates"], [learning_rate], "actual optimizer learning rate")
    presentations = responses_per_event * passes
    steps = presentations // 2
    expect(presentations % 2, 0, "two-response accumulation")
    for key, expected in (("responses", responses_per_event), ("presentations", presentations),
                          ("available_presentations", presentations), ("optimizer_steps", steps),
                          ("max_optimizer_steps_per_event", None)):
        expect(training[key], expected, f"training {key}")
    cumulative_steps = recipe["starting_optimizer_steps"] + steps
    cumulative_presentations = recipe["starting_presentations"] + presentations
    expect(training["cumulative_optimizer_step"], cumulative_steps, "training cumulative steps")
    expect(training["cumulative_presentation"], cumulative_presentations, "training cumulative presentations")
    expect(event["cumulative_optimizer_steps"], cumulative_steps, "event cumulative steps")
    expect(event["cumulative_presentations"], cumulative_presentations, "event cumulative presentations")

    collection_path = resolve(event["collection_path"], path.parent)
    collection = read_json(collection_path)
    expect(collection["status"], "collection_completed", "collection status")
    expect(collection["optimizer_steps"], 0, "collection optimizer work")
    manifest_path = resolve(collection["feedback_manifest"], collection_path.parent)
    manifest = read_json(manifest_path)
    outcomes_path = resolve(collection["outcomes_path"], collection_path.parent)
    outcomes = read_json(outcomes_path)
    expect(len(outcomes), collection["consumed_requests"], "consumed requests")
    expect(len(manifest), responses_per_event, "eligible manifest count")
    expect(collection["training_responses"], responses_per_event, "eligible receipt count")
    inputs = read_json(collection_path.parent / "inputs.json")
    consumed_ids = [row["request_id"] for row in outcomes]
    expect(consumed_ids, [row["record_id"] for row in inputs["requests"][:len(outcomes)]],
           "collection preserves sealed request order")
    expect(len(set(consumed_ids)), len(consumed_ids), "unique consumed request IDs")

    compact = [path, path.parent / "training_recipe.json", collection_path, manifest_path,
               outcomes_path, collection_path.parent / "inputs.json"]
    records, eligible_ids, payloads = {}, [], []
    teacher_preparation_seconds = 0.0
    for outcome in outcomes:
        generation_path = resolve(outcome["generation_path"], collection_path.parent)
        preparation_path = resolve(outcome["preparation_path"], collection_path.parent)
        response_path = generation_path.parent / "response.json"
        response, generation = read_json(response_path), read_json(generation_path)
        preparation = read_json(preparation_path)
        request_id = outcome["request_id"]
        expect(response["metadata"]["request_id"], request_id, "response source identity")
        expect(generation["request_id"], request_id, "generation source identity")
        for key in ("prompt_ids", "response_ids", "finish_reason"):
            expect(response[key], generation[key], f"saved canonical {key}")
        expect(len(response["response_ids"]), outcome["output_tokens"], "output length")
        compact.extend((response_path, generation_path, preparation_path))
        payloads.append({"path": str(generation_path.parent / "features.pt"),
                         "response_path": str(response_path), "request_id": request_id,
                         "training_eligible": outcome["training_eligible"]})
        teacher_preparation_seconds += preparation["teacher_preparation_seconds"]
        if outcome["training_eligible"]:
            records[response["record_id"]] = response
            eligible_ids.append(request_id)
    expect(len(records), responses_per_event, "distinct eligible training records")
    manifest_records = [read_json(resolve(item["response"], manifest_path.parent)) for item in manifest]
    expect([row["metadata"]["request_id"] for row in manifest_records], eligible_ids,
           "manifest follows eligible collection order")
    for item in manifest:
        response_path = resolve(item["response"], manifest_path.parent)
        expect(resolve(item["features"], manifest_path.parent), response_path.parent / "features.pt",
               "manifest feature binding")

    presentations_path = path.parent / "presentations.jsonl"
    rows = [json.loads(line) for line in presentations_path.read_text().splitlines() if line.strip()]
    expect(len(rows), presentations, "presentation log length")
    for pass_index in range(1, passes + 1):
        block = rows[(pass_index - 1) * responses_per_event:pass_index * responses_per_event]
        expect([row["pass"] for row in block], [pass_index] * responses_per_event, "pass boundaries")
        expect(Counter(row["record_id"] for row in block), Counter(records.keys()), "each response once per pass")
    for ordinal, row in enumerate(rows, 1):
        expect(row["presentation"], ordinal, "local presentation")
        expect(row["cumulative_presentation"], recipe["starting_presentations"] + ordinal,
               "global presentation")
        expect(row["cumulative_optimizer_step"], recipe["starting_optimizer_steps"] + ordinal // 2,
               "global Adam counter")
        expect(row.get("optimizer_step"), ordinal // 2 if ordinal % 2 == 0 else None,
               "two responses per optimizer step")
        if not math.isfinite(row["loss"]) or ("gradient_norm" in row and not math.isfinite(row["gradient_norm"])):
            raise ValueError(f"Nonfinite training receipt at presentation {ordinal}")
    compact.append(presentations_path)

    predictor_path = resolve(event["predictor_training_path"], path.parent)
    predictor = read_json(predictor_path)
    bindings = read_json(predictor_path.parent / "bindings.json")
    binding_ids = [row["record_id"] for row in bindings]
    if not binding_ids or not set(binding_ids).issubset(records):
        raise ValueError("Predictor readout is not bound to this event's feedback")
    for phase in ("before", "after"):
        readout_path = predictor_path.parent / f"{phase}.json"
        readout = read_json(readout_path)
        expect(readout["status"], "completed", f"predictor {phase} status")
        expect([(row["record_id"], row["anchors"]) for row in readout["responses"]],
               [(row["record_id"], row["anchors"]) for row in bindings], f"predictor {phase} bindings")
        compact.append(readout_path)
    history_path = resolve(predictor["history_path"], predictor_path.parent)
    history = read_json(history_path)
    expect(history["retention"], "cumulative", "predictor history retention")
    expect(predictor["fit"]["completed_transition"], f"D{event['event']}", "completed predictor transition")
    expect(predictor["next_predictor_version"], history["version"], "next predictor version")
    compact.extend((predictor_path, predictor_path.parent / "bindings.json", history_path))
    serving_path = resolve(event["serving_path"], path.parent)
    serving = read_json(serving_path)
    expect(serving["status"], "closed", "serving engine closure")
    compact.append(serving_path)
    startup = None
    if event["training_startup_path"]:
        startup_path = resolve(event["training_startup_path"], path.parent)
        startup = read_json(startup_path)
        compact.append(startup_path)
    checkpoint = resolve(event["published_draft"], path.parent)
    checkpoint_files = [inventory(checkpoint / filename)
                        for filename in ("model.safetensors", "config.json", "recovery.pt")]
    costs = {
        "collection_seconds": sum(row["collection_seconds"] for row in outcomes),
        "feedback_preparation_seconds": sum(row["feedback_preparation_seconds"] for row in outcomes),
        "teacher_preparation_seconds_nested": teacher_preparation_seconds,
        "training_seconds": training["training_seconds"],
        "predictor_before_seconds": predictor["before_seconds"],
        "predictor_after_seconds": predictor["after_seconds"],
        "predictor_fit_seconds": predictor["fit"]["wall_seconds"],
        "training_activation_seconds": event["training_activation_seconds"],
        "publication_and_offload_seconds": event["publication_and_offload_seconds"],
        "serving_loading_seconds": serving["loading_seconds"],
        "serving_shutdown_seconds": serving["shutdown_seconds"],
    }
    if any(value is None or not math.isfinite(value) or value < 0 for value in costs.values()):
        raise ValueError("Incomplete or invalid event cost receipt")
    return {"event": event["event"], "result_path": str(path), "checkpoint": str(checkpoint),
            "learning_rate": learning_rate, "passes": passes, "consumed_ids": consumed_ids,
            "eligible_ids": eligible_ids, "training_record_ids": list(records),
            "presentations": presentations, "optimizer_steps": steps,
            "starting_optimizer_steps": recipe["starting_optimizer_steps"],
            "starting_presentations": recipe["starting_presentations"],
            "cumulative_optimizer_steps": cumulative_steps,
            "cumulative_presentations": cumulative_presentations,
            "costs": costs, "startup": startup, "predictor_fit": predictor["fit"],
            "peak_training_cuda_bytes": event["peak_training_cuda_bytes"],
            "compact_artifacts": [inventory(item) for item in compact],
            "checkpoint_files": checkpoint_files, "feature_payloads": payloads}


def audit_run(run_result_path, *, trial, passes, learning_rate, start_event=4,
              stop_event=12, responses_per_event=128):
    """Audit the declared continuation, excluding inherited parent work from costs."""
    path = Path(run_result_path)
    result = read_json(path)
    expect(result["status"], "online_completed", "run status")
    refs = [row for row in result["events"] if start_event < row["event"] <= stop_event]
    expect([row["event"] for row in refs], list(range(start_event + 1, stop_event + 1)), "event horizon")
    events = [audit_event(resolve(row["result_path"], path.parent), passes=passes,
                          learning_rate=learning_rate, responses_per_event=responses_per_event)
              for row in refs]
    if not events:
        raise ValueError("The declared continuation contains no events")
    for previous, current in zip(events, events[1:]):
        for stem in ("optimizer_steps", "presentations"):
            expect(current[f"starting_{stem}"], previous[f"cumulative_{stem}"], f"continuous {stem}")
    expect(result["cumulative_optimizer_steps"], events[-1]["cumulative_optimizer_steps"], "final Adam steps")
    expect(result["cumulative_presentations"], events[-1]["cumulative_presentations"], "final presentations")
    all_ids = [request_id for event in events for request_id in event["consumed_ids"]]
    expect(len(set(all_ids)), len(all_ids), "no reused feedback IDs within continuation")
    evaluation_refs = {key: str(resolve(value, path.parent)) for key, value in result.items()
                       if key.endswith("evaluation_path") and value}
    return {"trial": trial, "status": "audited", "run_result": str(path), "events": events,
            "new_optimizer_steps": sum(row["optimizer_steps"] for row in events),
            "new_presentations": sum(row["presentations"] for row in events),
            "costs": {key: sum(event["costs"][key] for event in events) for key in events[0]["costs"]},
            "run_elapsed_seconds": result["elapsed_seconds"], "evaluation_refs": evaluation_refs,
            "cost_note": "Teacher preparation is nested in feedback preparation; startup is separate. "
                         "Run elapsed and component timers overlap and must not be summed."}


def compare_feedback_ids(audits):
    """Expose arm-dependent eligibility; never replace actual IDs with matched IDs."""
    if not audits:
        return []
    baseline = audits[0]
    comparisons = []
    for other in audits[1:]:
        baseline_events = {event["event"]: event for event in baseline["events"]}
        other_events = {event["event"]: event for event in other["events"]}
        for event in sorted(set(baseline_events) | set(other_events)):
            left = baseline_events.get(event, {}).get("eligible_ids")
            right = other_events.get(event, {}).get("eligible_ids")
            comparisons.append({"baseline": baseline["trial"], "trial": other["trial"], "event": event,
                                "same_ordered_eligible_ids": left is not None and left == right,
                                "baseline_ids": left, "trial_ids": right})
    return comparisons


def write_receipt(path, payload):
    """Publish the deletion ledger before unlinking any payload."""
    pending = path.with_suffix(".pending")
    with pending.open("w") as stream:
        json.dump(payload, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def retire_event_features(event_result_path, *, owned_root, role, allow_parent=False,
                          allow_qualification=False):
    """Retire completed-event features only; CPU mmap does not initialize CUDA.

    Call after the event has published its full checkpoint. Later events use
    cumulative predictor rows and the checkpoint, never these teacher tensors.
    A prepared ledger permits resuming interrupted deletion without guessing.
    """
    started = time.perf_counter()
    path, owned_root = Path(event_result_path), Path(owned_root).resolve()
    path.resolve().relative_to(owned_root)
    event = read_json(path)
    if role not in ("trial", "parent", "qualification"):
        raise ValueError("Retirement requires an explicit artifact role")
    if (role == "parent" or (role == "trial" and event["event"] <= 4)) and not allow_parent:
        raise ValueError("Parent feature payloads are protected")
    if role == "qualification" and not allow_qualification:
        raise ValueError("Qualification feature payloads are protected")
    recipe = event["recipe"]
    audit = audit_event(path, passes=recipe["passes_per_event"],
                        learning_rate=recipe["learning_rate"],
                        responses_per_event=event["training"]["responses"])
    receipt_path = path.parent / "feature_retirement.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        expect(receipt["event_result"], str(path), "retirement event")
        if receipt["status"] == "retired":
            expect([Path(row["path"]).exists() for row in receipt["features"]],
                   [False] * len(receipt["features"]), "retired payload absence")
            return receipt
        for artifact in receipt["retained_evidence"]:
            expect(inventory(artifact["path"], digest=True), artifact, "retained evidence identity")
    else:
        # Import only for the explicitly requested CPU retirement operation.
        import torch
        from safetensors import safe_open
        torch.set_num_threads(min(4, torch.get_num_threads()))
        with safe_open(Path(audit["checkpoint"]) / "model.safetensors", framework="pt", device="cpu") as weights:
            if not list(weights.keys()):
                raise ValueError("Published checkpoint has no draft tensors")
        read_json(Path(audit["checkpoint"]) / "config.json")
        recovery = torch.load(Path(audit["checkpoint"]) / "recovery.pt", map_location="cpu",
                              weights_only=True, mmap=True)
        expect(recovery["boundary"], "completed_event", "recovery boundary")
        expect(recovery["accumulation"], 0, "empty checkpoint accumulation")
        expect(recovery["progress"]["optimizer_steps"], audit["cumulative_optimizer_steps"],
               "recovery Adam counter")
        expect(recovery["progress"]["presentations"], audit["cumulative_presentations"],
               "recovery presentations")
        history = read_json(path.parent / "predictor/history.json")
        expect(recovery["predictor_history"], history, "embedded cumulative predictor history")
        del recovery
        features = []
        for payload in audit["feature_payloads"]:
            feature_path = Path(payload["path"])
            feature_path.resolve().relative_to(owned_root)
            if feature_path.is_symlink() or feature_path.name != "features.pt":
                raise ValueError(f"Not an owned feature payload: {feature_path}")
            packet = torch.load(feature_path, map_location="cpu", weights_only=True, mmap=True)
            response = read_json(payload["response_path"])
            expect(packet["record_id"], response["record_id"], "feature record binding")
            expect(packet["input_ids"].tolist(), [response["prompt_ids"] + response["response_ids"]],
                   "feature token binding")
            expect(packet["prompt_length"], len(response["prompt_ids"]), "feature prompt boundary")
            length = len(response["prompt_ids"]) + len(response["response_ids"])
            for name in ("hidden_states", "target_last_hidden_states"):
                expect(list(packet[name].shape[:2]), [1, length], f"{name} row alignment")
            features.append({**payload, **inventory(feature_path, digest=True),
                             "tensors": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                         for name, value in packet.items() if torch.is_tensor(value)},
                             "label_binding": packet["label_binding"], "retired": False})
            del packet
        retained = audit["compact_artifacts"] + audit["checkpoint_files"]
        receipt = {"status": "prepared", "event_result": str(path), "role": role,
                   "features": features,
                   "retained_evidence": [inventory(row["path"], digest=True) for row in retained],
                   "lost_capability": "Teacher tensors were deleted, not archived. Exact feature replay "
                                      "requires regeneration; completed checkpoint/resume and compact evidence remain.",
                   "bytes_retired": 0}
        write_receipt(receipt_path, receipt)
    for feature in receipt["features"]:
        feature_path = Path(feature["path"])
        feature_path.resolve().relative_to(owned_root)
        if feature_path.exists():
            expect(inventory(feature_path, digest=True),
                   {key: feature[key] for key in ("path", "bytes", "sha256")}, "feature before deletion")
            feature_path.unlink()
        feature["retired"] = True
        receipt["bytes_retired"] = sum(row["bytes"] for row in receipt["features"] if row["retired"])
        write_receipt(receipt_path, receipt)
    receipt.update(status="retired", retirement_seconds=time.perf_counter() - started)
    write_receipt(receipt_path, receipt)
    return receipt
