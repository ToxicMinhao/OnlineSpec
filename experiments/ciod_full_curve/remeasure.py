"""Remeasure the sealed plateau and E58 on the full panel, AB/BA/AB/BA.

This module does no training, no checkpoint selection and no output-equality
stopping. Each activation invokes Graduate with repeats=1 and record policy.
The CPU reporter averages actual counts and preserves every raw trajectory.
"""

import argparse
import os
from pathlib import Path
import time

from experiments.ciod_full_curve.analysis import (
    PANEL_SIZE, analyze_curve, read_json, resolve_path, sha256, write_json,
)


def activation_plan(panel_size=PANEL_SIZE):
    """Balanced checkpoint starts and the same cyclic request order per pair."""
    if panel_size % 4:
        raise ValueError("Four evenly spaced request rotations require panel size divisible by four")
    plan = []
    for pair, order in enumerate(("AB", "BA", "AB", "BA"), 1):
        offset = (pair - 1) * panel_size // 4
        ordinals = list(range(offset, panel_size)) + list(range(offset))
        for arm in order:
            plan.append({"activation": len(plan) + 1, "pair": pair, "arm": arm,
                         "request_rotation": offset, "request_ordinals": ordinals})
    return plan


def load_selection(root):
    root = Path(root)
    selection_path = root / "analysis" / "selection.json"
    selection = read_json(selection_path)
    curve_path = root / "curve.json"
    curve = read_json(curve_path)
    points = curve["points"] if isinstance(curve, dict) else curve
    if (not selection.get("raw_verified") or selection["curve_sha256"] != sha256(curve_path)
            or [point["event"] for point in points] != list(range(59))):
        raise ValueError("Remeasurement requires a sealed, raw-verified, unchanged complete E0--E58 curve")
    event = selection["plateau_event"]
    if ((event is None and selection["status"] != "no_plateau")
            or (event is not None and (selection["status"] != "selected" or not 1 <= event <= 49))):
        raise ValueError("Invalid sealed plateau identity")
    return selection_path, selection, points


def run_remeasurement(root, config_path, device="0"):
    root, config_path = Path(root).resolve(), Path(config_path).resolve()
    selection_path, selection, points = load_selection(root)
    output = root / "remeasurement"
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = read_json(manifest_path)
        if (previous.get("selection_sha256") == sha256(selection_path)
                and previous.get("status") in ("completed", "skipped_no_plateau")):
            return previous
        raise FileExistsError("Remeasurement already has retained work; diagnose and preserve it before a scoped continuation")
    started = time.perf_counter()
    manifest = {"schema": "ciod_full_curve_remeasurement_v1", "status": "planned",
                "selection_path": str(selection_path), "selection_sha256": sha256(selection_path),
                "curve_sha256": selection["curve_sha256"], "plateau_event": selection["plateau_event"],
                "config_path": str(config_path), "config_sha256": sha256(config_path),
                "physical_gpu": str(device), "reference_policy": "record", "repeats_per_activation": 1,
                "pair_orders": ["AB", "BA", "AB", "BA"], "panel_size": PANEL_SIZE,
                "explicit_warmup_generations": 0, "training_responses": 0, "optimizer_updates": 0,
                "planned_timed_generations": 0 if selection["plateau_event"] is None else 8 * PANEL_SIZE,
                "activations": [], "elapsed_seconds": 0.0,
                "native_time_scope": "synchronous engine.generate API time, excluding loading and outer trace/IPC/file work",
                "order_scope": "four pairs; two starts per checkpoint; cyclic prompt shifts 0/64/128/192, same order within each pair"}
    if selection["plateau_event"] is None:
        manifest.update(status="skipped_no_plateau", reason="No checkpoint satisfies the fixed rule; no replacement or extension")
        write_json(manifest_path, manifest)
        return manifest
    if str(device) != "0" or os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
        raise ValueError("This fixed experiment permits physical GPU0 only")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    write_json(manifest_path, manifest)
    try:
        # Delay serving imports so planning, analysis and no-plateau handling are CPU-only.
        from graduate.config.settings import load_config
        from graduate.feedback.requests import restore_requests
        from graduate.online.evaluation import evaluate_checkpoint, reference_input_errors
        from graduate.serving.engine import load_generator
        from graduate.training.checkpoint import preserve_training_rng
        from experiments.ciod_full_curve.resources import QuietServing

        config = load_config(config_path)
        config = config.model_copy(update={"evaluation": config.evaluation.model_copy(update={"repeats": 1})})
        e0_result_path = resolve_path(points[0]["evaluation_path"], root)
        e0_result = read_json(e0_result_path)
        e0_inputs = read_json(e0_result_path.parent / "inputs.json")
        prepared = restore_requests(e0_inputs["requests"])
        references = read_json(resolve_path(e0_result["references_path"], e0_result_path.parent))
        if len(prepared) != PANEL_SIZE or len({request.record_id for request, _ in prepared}) != PANEL_SIZE:
            raise ValueError("Final remeasurement requires the complete original 256-request panel")
        if reference_input_errors(prepared, references):
            raise ValueError("Original E0 exact input/reference binding differs")
        original = e0_inputs["configuration"]
        if (config.model_dump(mode="json")["serving"] != original["serving"]
                or str(config.models.target) != original["models"]["target"]):
            raise ValueError("Remeasurement changed the frozen target or serving settings")
        checkpoints = {"A": points[selection["plateau_event"]], "B": points[58]}
        manifest.update(status="running", panel_record_ids=[request.record_id for request, _ in prepared],
                        references_path=str(resolve_path(e0_result["references_path"], e0_result_path.parent)),
                        checkpoint_events={arm: point["event"] for arm, point in checkpoints.items()})
        write_json(manifest_path, manifest)
        for planned in activation_plan():
            point = checkpoints[planned["arm"]]
            activation = {**planned, "event": point["event"], "checkpoint": point["checkpoint"], "status": "starting"}
            activation_dir = output / f"activation-{planned['activation']:02d}-pair-{planned['pair']}-{planned['arm']}"
            activation_dir.mkdir(parents=True)
            activation["evaluation_path"] = str(activation_dir / "evaluation" / "result.json")
            manifest["active_activation"] = activation
            write_json(manifest_path, manifest)
            selected_config = config.with_draft(Path(point["checkpoint"]))
            ordered = [prepared[index] for index in planned["request_ordinals"]]
            activation_started = time.perf_counter()
            with QuietServing(root)("serving"), preserve_training_rng():
                loading_started = time.perf_counter()
                with load_generator(selected_config, activation_dir / "native") as generator:
                    activation["loading_seconds"] = time.perf_counter() - loading_started
                    result = evaluate_checkpoint(selected_config, ordered, activation_dir / "evaluation",
                                                 references=references, generator=generator, reference_policy="record")
                    activation["evaluation_elapsed_seconds"] = result["elapsed_seconds"]
                    if result["status"] != "completed" or not result["metrics_valid"]:
                        raise RuntimeError("Incomplete/invalid native activation; preserve its raw records")
                    activation["peak_cuda_bytes"] = result.get("peak_cuda_bytes")
            activation.update(status="completed", activation_elapsed_seconds=time.perf_counter() - activation_started)
            manifest["activations"].append(activation)
            manifest.pop("active_activation", None)
            manifest["elapsed_seconds"] = time.perf_counter() - started
            write_json(manifest_path, manifest)
        manifest.update(status="completed", elapsed_seconds=time.perf_counter() - started)
        write_json(manifest_path, manifest)
    except BaseException as error:
        manifest.update(status="failed", elapsed_seconds=time.perf_counter() - started,
                        error={"type": type(error).__name__, "message": str(error)})
        write_json(manifest_path, manifest)
        raise
    analyze_curve(root, require_complete=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="0")
    arguments = parser.parse_args()
    result = run_remeasurement(arguments.root, arguments.config, arguments.device)
    print(result["status"])


if __name__ == "__main__":
    main()
