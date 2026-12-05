"""One fresh, constant-recipe CIOD trajectory with its complete development curve.

The native workflow owns training and evaluation execution. This observer only
audits completed boundaries, measures the intermediate checkpoints, and retires
consumed payloads outside request timing. All model exports remain available.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

from graduate.config.settings import load_config
from graduate.storage import write_json
from experiments.ciod_recipe_search.accounting import (
    audit_event, expect, inventory, retire_event_features,
)


EVENTS = 58
RESPONSES = 128
PASSES = 2
LEARNING_RATE = 1.5e-4
PANEL_SIZE = 256
BOUNDARY_FREE_BYTES = 420_000_000_000


def read_json(path):
    return json.loads(Path(path).read_text())


def check_storage(root):
    free = shutil.disk_usage(root).free
    if free < BOUNDARY_FREE_BYTES:
        raise ValueError(f"Full-curve boundary needs 400 GB reserve plus 20 GB pending writes; free={free}.")


def owned(path, root):
    """Bind deletion candidates to this run; reject symlink escapes and aliases."""
    path, root = Path(path).absolute(), Path(root).resolve()
    path.relative_to(root)
    for ancestor in (path, *path.parents):
        if ancestor == root:
            break
        if ancestor.is_symlink():
            raise ValueError(f"Symlink is not an owned run artifact: {path}")
    path.resolve().relative_to(root)
    return path


def check_config(config, root):
    """Reject changes to the requested recipe rather than silently fixing them."""
    expect(config.online.events, EVENTS, "event horizon")
    expect(config.evaluation.repeats, 1, "curve repeats")
    for name, value in (("responses_per_event", RESPONSES), ("passes_per_event", PASSES),
                        ("learning_rate", LEARNING_RATE), ("learning_rate_schedule", "constant"),
                        ("microbatch_size", 1), ("accumulation_steps", 2),
                        ("max_optimizer_steps_per_event", None)):
        expect(getattr(config.training, name), value, f"training {name}")
    expect(config.objective.continuation, "adapt", "CIOD objective")
    expect(config.objective.predictor, None, "fresh predictor initialization")
    if config.predictor_training is None:
        raise ValueError("CIOD requires cumulative online predictor training.")
    owned(config.online.output_dir, root)


def _training_audit(event, config, root):
    checkpoint = owned(config.models.draft, root)
    result_path = checkpoint.parent / "result.json"
    report = read_json(result_path)
    expect(report["event"], event, "event identity")
    expect(report["published_draft"], str(checkpoint), "published checkpoint identity")
    audit = audit_event(result_path, passes=PASSES, learning_rate=LEARNING_RATE,
                        responses_per_event=RESPONSES)
    expect(audit["starting_optimizer_steps"], (event - 1) * RESPONSES, "continuous Adam steps")
    expect(audit["starting_presentations"], (event - 1) * RESPONSES * PASSES,
           "continuous presentations")
    expect(audit["cumulative_optimizer_steps"], event * RESPONSES, "cumulative Adam steps")
    expect(audit["cumulative_presentations"], event * RESPONSES * PASSES,
           "cumulative presentations")
    audit_path = root / "audits" / f"E{event:02d}.json"
    write_json(audit_path, audit)
    return audit_path, audit


def retire_features(event_result, root):
    """Use the qualified retirement check without leaking its thread setting."""
    receipt_path = Path(event_result).parent / "feature_retirement.json"
    if receipt_path.exists() and read_json(receipt_path).get("status") == "retired":
        receipt = read_json(receipt_path)
        expect(receipt["event_result"], str(event_result), "retirement event identity")
        if any(owned(row["path"], root).exists() for row in receipt["features"]):
            raise ValueError("A retired event feature payload has reappeared.")
        return receipt_path
    import torch

    threads = torch.get_num_threads()
    before = shutil.disk_usage(root).free
    try:
        # allow_parent only disables the inherited Stage-A E1..E4 protection;
        # all 58 events here are the same fresh trajectory and recipe.
        receipt = retire_event_features(event_result, owned_root=root, role="trial", allow_parent=True)
    finally:
        torch.set_num_threads(threads)
    receipt.update(free_bytes_before=before, free_bytes_after=shutil.disk_usage(root).free)
    write_json(receipt_path, receipt)
    return receipt_path


def retire_recoveries(points, root):
    """Retain the newest two completed recovery states and every model export.

    Each consumed-feature receipt already binds the completed recovery, model,
    configuration and compact evidence by digest. Save the exact retirement
    ledger before unlinking only the older recovery.pt, with no glob deletion.
    """
    trained = [point for point in points if point["event"] > 0]
    for point in trained[:-2]:
        ledger_path = root / "retention" / f"recovery-E{point['event']:02d}.json"
        recovery = owned(Path(point["checkpoint"]) / "recovery.pt", root)
        if recovery.name != "recovery.pt":
            raise ValueError("Only recovery.pt may be retired.")
        if ledger_path.exists():
            ledger = read_json(ledger_path)
            expect(ledger["recovery"]["path"], str(recovery), "recovery ledger identity")
            if ledger["status"] == "retired":
                expect(recovery.exists(), False, "retired recovery absence")
                continue
        else:
            features_path = owned(point["feature_retirement_path"], root)
            features = read_json(features_path)
            expect(features["status"], "retired", "consumed feature retirement")
            evidence = features["retained_evidence"]
            matching = [item for item in evidence if item["path"] == str(recovery)]
            expect(len(matching), 1, "bound recovery evidence")
            ledger = {
                "status": "prepared", "event": point["event"], "recovery": matching[0],
                "feature_retirement_path": str(features_path),
                "feature_retirement_sha256": inventory(features_path, digest=True)["sha256"],
                "retained_evidence": [item for item in evidence if item["path"] != str(recovery)],
                "newest_recovery_checkpoints": [item["checkpoint"] for item in trained[-2:]],
                "reason": "Keep the newest two recovery states and all model exports for the full curve.",
                "lost_capability": "This older Adam/RNG recovery was deleted, not archived; exact resume "
                                   "from this boundary is lost. The model remains available for evaluation.",
                "free_bytes_before": shutil.disk_usage(root).free,
            }
            write_json(ledger_path, ledger)
        # Verify compact evidence and the export before retiring any recovery.
        for artifact in ledger["retained_evidence"]:
            expect(inventory(artifact["path"], digest=True), artifact, "retained evidence identity")
        for checkpoint in ledger["newest_recovery_checkpoints"]:
            if not owned(Path(checkpoint) / "recovery.pt", root).is_file():
                raise ValueError("A newest recovery state is missing; do not retire older recovery.")
        if recovery.exists():
            expect(inventory(recovery, digest=True), ledger["recovery"], "recovery before retirement")
            recovery.unlink()
        ledger.update(status="retired", bytes_retired=ledger["recovery"]["bytes"],
                      free_bytes_after=shutil.disk_usage(root).free)
        write_json(ledger_path, ledger)


class FullCurveObserver:
    """Reuse E0/E58, score E1..E57, and persist each completed curve point."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _points(self):
        return [read_json(path) for path in sorted((self.root / "curve").glob("E*.json"))]

    def _save_curve(self):
        points = self._points()
        if points:
            expect([point["event"] for point in points], list(range(len(points))), "contiguous curve")
        write_json(self.root / "curve.json", {
            "schema": "ciod_full_curve_v1", "reference_policy": "record", "repeats": 1,
            "panel_size": PANEL_SIZE, "points": points,
            "speedup_scope": "E0 native API seconds / current native API seconds on the same panel; "
                             "outputs may differ; this excludes training and observer/retirement costs.",
        })
        return points

    def __call__(self, *, event, config, requests, destination, generator, references, evaluation):
        from graduate.online.evaluation import evaluate_checkpoint

        if not 0 <= event <= EVENTS:
            raise ValueError("Observer event is outside the requested trajectory.")
        expect(config.evaluation.repeats, 1, "curve repeats")
        expect(len(requests), PANEL_SIZE, "fixed development panel size")
        check_storage(self.root)
        receipt_path = self.root / "curve" / f"E{event:02d}.json"
        if receipt_path.exists():
            point = read_json(receipt_path)
            expect(point["checkpoint"], str(config.models.draft), "reused curve checkpoint")
        else:
            audit_path, audit = _training_audit(event, config, self.root) if event else (None, None)
            if evaluation is None:
                if event in (0, EVENTS) or generator is None:
                    raise ValueError("Endpoint evaluations must be reused from the native workflow.")
                evaluation = evaluate_checkpoint(config, requests, destination, references=references,
                                                 generator=generator, reference_policy="record")
            expect(evaluation["status"], "completed", "curve evaluation status")
            expect(evaluation["reference_policy"], "record", "curve reference policy")
            expect(evaluation["valid_executions"], PANEL_SIZE, "curve execution count")
            expect(evaluation["checkpoint"], str(config.models.draft), "evaluation checkpoint")
            totals = evaluation["totals"]
            native = totals["mean_native_generation_seconds"]
            if not isinstance(native, (int, float)) or not math.isfinite(native) or native <= 0:
                raise ValueError("Curve requires a positive finite native generation time.")
            calls = totals["verification_calls"]
            baseline = read_json(self.root / "curve/E00.json")["native_generation_seconds"] if event else native
            point = {
                "event": event, "checkpoint": str(config.models.draft),
                "evaluation_path": str(Path(evaluation["records_path"]).parent / "result.json"),
                "native_generation_seconds": native, "request_seconds": totals["mean_request_seconds"],
                "verification_calls": calls, "accepted_draft_tokens": totals["accepted_draft_tokens"],
                "accepted_draft_tokens_per_call": totals["accepted_draft_tokens"] / calls if calls else None,
                "output_tokens": totals["output_tokens"], "committed_progress": totals["committed_progress"],
                "valid_executions": evaluation["valid_executions"],
                "reference_mismatches": evaluation.get("reference_mismatches", 0),
                "cumulative_training_responses": event * RESPONSES,
                "optimizer_updates": audit["cumulative_optimizer_steps"] if audit else 0,
                "presentations": audit["cumulative_presentations"] if audit else 0,
                "speedup": baseline / native, "training_audit_path": str(audit_path) if audit_path else None,
                "event_result_path": audit["result_path"] if audit else None,
                "extra_generation_warmups": 0,
            }
            write_json(receipt_path, point)
        # Persist scoring before cleanup, so an interrupted cleanup does not
        # repeat valid native work. Existing receipts bypass audits that need
        # an older recovery which this policy has intentionally retired.
        self._save_curve()
        if event:
            feature_receipt = retire_features(point["event_result_path"], self.root)
            point["feature_retirement_path"] = str(feature_receipt)
            write_json(receipt_path, point)
            retire_recoveries(self._save_curve(), self.root)


def run(config_path, root, *, resume=None):
    from graduate.online.workflow import run_online
    from .resources import QuietServing

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    check_config(config, root)
    check_storage(root)
    if config.online.resume_from is not None:
        raise ValueError("Keep the configuration fresh; pass an explicit --resume for failure recovery.")
    if resume is not None:
        resume = owned(resume, root)
        if not (resume / "recovery.pt").is_file():
            raise ValueError("Explicit resume requires a retained complete recovery state.")
        config = config.model_copy(update={"online": config.online.model_copy(update={"resume_from": resume})})
    elif (root / "curve.json").exists():
        raise ValueError("This root already contains curve work; do not silently restart training.")
    completed = None
    final_point = root / "curve" / f"E{EVENTS:02d}.json"
    if resume is not None and final_point.exists():
        final = read_json(final_point)
        expect(final["checkpoint"], str(resume), "completed endpoint recovery")
        evaluation = read_json(final["evaluation_path"])
        completed = {str(EVENTS): [row["raw_path"] for row in read_json(evaluation["records_path"])]}
    result = run_online(config, event_observer=FullCurveObserver(root), reference_policy="record",
                        phase_guard=QuietServing(root),
                        completed_evaluation_records=completed)
    expect(result["status"], "online_completed", "full-curve completion")
    expect(result["completed_events"], EVENTS, "completed events")
    expect(result["cumulative_optimizer_steps"], EVENTS * RESPONSES, "final Adam steps")
    expect(result["cumulative_presentations"], EVENTS * RESPONSES * PASSES, "final presentations")
    expect(len(read_json(root / "curve.json")["points"]), EVENTS + 1, "complete curve length")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    receipt_path = args.root / "attempts" / f"{time.time_ns()}.json"
    receipt = {
        "status": "running", "started_epoch": started, "pid": os.getpid(),
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "execution_commit": os.environ.get("CIOD_EXECUTION_COMMIT"),
        "config": str(args.config.resolve()), "resume": str(args.resume) if args.resume else None,
    }
    write_json(receipt_path, receipt)
    try:
        receipt["result"] = run(args.config, args.root, resume=args.resume)
        receipt["status"] = "completed"
    except BaseException as error:
        receipt.update(status="failed", error={"type": type(error).__name__, "message": str(error)},
                       traceback=traceback.format_exc())
        raise
    finally:
        receipt.update(ended_epoch=time.time(), elapsed_seconds=time.time() - started)
        write_json(receipt_path, receipt)


if __name__ == "__main__":
    main()
