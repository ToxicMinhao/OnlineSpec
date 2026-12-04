"""Focused retained-state checks for the recipe fork and development observer."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from graduate.storage import write_json
from graduate.training.predictor import PredictorHistory


def read_json(path):
    return json.loads(Path(path).read_text())


def completed_job(path):
    receipt = read_json(path)
    if receipt["status"] != "completed":
        raise ValueError(f"Job did not complete: {path}")
    return receipt["result"]


def event_records(checkpoint):
    event_dir = Path(checkpoint).parent
    result = read_json(event_dir / "result.json")
    collection = read_json(result["collection_path"])
    outcomes_path = Path(result["collection_path"]).parent / "outcomes.json"
    outcomes = read_json(outcomes_path)
    identities, tokens = {}, []
    for outcome in outcomes:
        generation = read_json(outcome["generation_path"])
        response = read_json(Path(outcome["generation_path"]).parent / "response.json")
        if (response["record_id"] != response["session_id"] + ":" + outcome["request_id"]
                or response["metadata"]["request_id"] != outcome["request_id"]
                or generation["request_id"] != outcome["request_id"]
                or any(response[name] != generation[name]
                       for name in ("prompt_ids", "response_ids", "finish_reason"))):
            raise ValueError("Collection session/source identity or token binding is inconsistent.")
        identities[response["record_id"]] = outcome["request_id"]
        tokens.append({"record_id": outcome["request_id"],
                       "eligible": outcome["training_eligible"],
                       "prompt_ids": generation["prompt_ids"],
                       "response_ids": generation["response_ids"],
                       "finish_reason": generation["finish_reason"]})
    presentations = [json.loads(line) for line in (event_dir / "presentations.jsonl").read_text().splitlines()]
    return result, collection, identities, tokens, presentations


def normalize_history(value, identities):
    """Ignore only known session identity prefixes and fit wall-clock measurements."""
    if isinstance(value, dict):
        return {key: normalize_history(item, identities) for key, item in value.items()
                if key != "wall_seconds"}
    if isinstance(value, (list, tuple)):
        return [normalize_history(item, identities) for item in value]
    if isinstance(value, str):
        if value in identities:
            return identities[value]
        if value.startswith('["D'):
            identity = json.loads(value)
            if len(identity) == 2 and identity[1] in identities:
                return json.dumps([identity[0], identities[identity[1]]], separators=(",", ":"))
    return value


def compare_tree(left, right, path, failures, counts):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        counts["tensors"] += 1
        equal = left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
        if not equal:
            detail = {"path": path, "kind": "tensor", "left_shape": list(left.shape),
                      "right_shape": list(right.shape)}
            if left.shape == right.shape:
                detail["different_coordinates"] = int((left != right).sum())
                detail["max_absolute_difference"] = float((left.float() - right.float()).abs().max())
            failures.append(detail)
    elif isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            failures.append({"path": path, "kind": "keys"})
        for key in left.keys() & right.keys():
            compare_tree(left[key], right[key], f"{path}.{key}", failures, counts)
    elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            failures.append({"path": path, "kind": "length", "left": len(left), "right": len(right)})
        for index, (a, b) in enumerate(zip(left, right)):
            compare_tree(a, b, f"{path}[{index}]", failures, counts)
    else:
        counts["scalars"] += 1
        if type(left) is not type(right) or left != right:
            # Keep the first scalar differences compact; tensor failures are all retained.
            if sum(row["kind"] == "value" for row in failures) < 40:
                failures.append({"path": path, "kind": "value", "left": left, "right": right})
            counts["scalar_mismatches"] += 1


def compare_observer(on_path, off_path, output):
    on, off = completed_job(on_path), completed_job(off_path)
    paths = [Path(job["final_draft"]) for job in (on, off)]
    failures = []
    counts = {"tensors": 0, "scalars": 0, "scalar_mismatches": 0}
    with safe_open(paths[0] / "model.safetensors", framework="pt") as a, \
            safe_open(paths[1] / "model.safetensors", framework="pt") as b:
        if a.keys() != b.keys():
            failures.append({"path": "draft", "kind": "keys"})
        for name in sorted(set(a.keys()) & set(b.keys())):
            compare_tree(a.get_tensor(name), b.get_tensor(name), f"draft.{name}", failures, counts)
    recoveries = [torch.load(path / "recovery.pt", map_location="cpu", weights_only=True, mmap=True)
                  for path in paths]
    details = [event_records(path) for path in paths]
    for name in ("optimizer", "rng", "trainable_names", "training_mode", "boundary", "accumulation"):
        compare_tree(recoveries[0][name], recoveries[1][name], name, failures, counts)
    for name in ("request_offset", "presentations", "optimizer_steps", "feedback_inputs", "evaluation_inputs"):
        compare_tree(recoveries[0]["progress"][name], recoveries[1]["progress"][name],
                     f"progress.{name}", failures, counts)
    for index, label in ((3, "collected_inputs_outputs"), (4, "presentations")):
        values = [normalize_history(detail[index], detail[2]) for detail in details]
        compare_tree(*values, label, failures, counts)
    histories = [normalize_history(recovery["predictor_history"], detail[2])
                 for recovery, detail in zip(recoveries, details)]
    compare_tree(*histories, "predictor_history", failures, counts)
    for name in ("bindings.json", "before.json", "after.json"):
        values = []
        for path, detail in zip(paths, details):
            value = read_json(path.parent / "predictor" / name)
            if isinstance(value, dict):
                value.pop("seconds", None)
                value.pop("peak_cuda_bytes", None)
            values.append(normalize_history(value, detail[2]))
        compare_tree(*values, f"readout.{name}", failures, counts)
    result = {"status": "passed" if not failures else "failed", "criterion": "exact",
              "on_job": str(on_path), "off_job": str(off_path), "counts": counts,
              "failures": failures, "excluded_fields": ["paths", "timestamps", "session prefixes bound to source IDs",
                                                            "fit/readout time", "readout peak memory", "evaluation output"]}
    write_json(output, result)
    return result


def check_parent(job_path, output):
    result = completed_job(job_path)
    checkpoint = Path(result["final_draft"])
    state = torch.load(checkpoint / "recovery.pt", map_location="cpu", weights_only=True, mmap=True)
    history = state.get("predictor_history")
    progress = state["progress"]
    failures = []
    expected = {"completed_events": 4, "cumulative_optimizer_steps": 512,
                "cumulative_presentations": 1024}
    for key, value in expected.items():
        if result[key] != value:
            failures.append(key)
    for key, value in (("optimizer_steps", 512), ("presentations", 1024)):
        if progress.get(key) != value:
            failures.append(f"recovery.progress.{key}")
    if [event.get("event") for event in progress.get("events", [])] != [1, 2, 3, 4]:
        failures.append("recovery.progress.events")
    history_error = None
    try:
        restored_history = PredictorHistory.from_dict(history)
        if (restored_history.candidate is None or restored_history.initial is not None
                or restored_history.seed_transitions
                or [row["transition"] for row in restored_history.transitions] != ["D1", "D2", "D3", "D4"]
                or [row["for_event"] for row in restored_history.fits] != [1, 2, 3, 4]):
            failures.append("complete parent/predictor history")
    except (KeyError, TypeError, ValueError) as error:
        history_error = {"type": type(error).__name__, "message": str(error)}
        failures.append("predictor history validation")
    if state["accumulation"] != 0:
        failures.append("complete parent/predictor history")
    steps = sorted({int(row["step"]) for row in state["optimizer"]["state"].values()})
    if steps != [512]:
        failures.append("Adam counters")
    event_ids = []
    for event in result["events"]:
        rows = read_json(Path(event["result_path"]).parent / "collection/outcomes.json")
        eligible = [row["request_id"] for row in rows if row["training_eligible"]]
        if len(eligible) != 128:
            failures.append(f"event {event['event']} feedback count")
        event_ids.extend(eligible)
    if len(event_ids) != len(set(event_ids)):
        failures.append("duplicate training identities")
    receipt = {"status": "passed" if not failures else "failed", "failures": failures,
               "checkpoint": str(checkpoint), "eligible_responses": len(event_ids),
               "input_cursor": progress["request_offset"], "optimizer_steps": steps,
               "recovery_progress": {"optimizer_steps": progress.get("optimizer_steps"),
                                     "presentations": progress.get("presentations"),
                                     "events": [row.get("event") for row in progress.get("events", [])]},
               "predictor_history_valid": history_error is None,
               "predictor_history_error": history_error,
               "predictor_version": history.get("version") if isinstance(history, dict) else None,
               "predictor_rows": (sum(len(row["rows"]) for row in history["transitions"])
                                  if history_error is None else None),
               "fits": ([{key: value for key, value in row.items() if key != "wall_seconds"}
                         for row in history["fits"]] if history_error is None else None)}
    write_json(output, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("parent", "observer"))
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (check_parent(args.left, args.output) if args.action == "parent"
              else compare_observer(args.left, args.right, args.output))
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
