"""One isolated Stage A training or serving job, using Graduate's native path."""

import argparse
import json
import os
from pathlib import Path
import time
import traceback

from graduate.config.settings import load_config
from graduate.storage import write_json


def read_json(path):
    return json.loads(Path(path).read_text())


def check_completed_event(event, config):
    """Check the included native event before permitting its next collection."""
    checkpoint = config.models.draft
    report = read_json(checkpoint.parent / "result.json")
    training, recipe = report["training"], report["recipe"]
    # Every trial inherits E4's fixed startup, including changed-pass/LR forks.
    passes = 2 if event == 4 else config.training.passes_per_event
    learning_rate = 3e-4 if event == 4 else config.training.learning_rate
    collection = read_json(report["collection_path"])
    outcomes = read_json(collection["outcomes_path"])
    identities = [row["request_id"] for row in outcomes if row["training_eligible"]]
    effective = recipe["effective_learning_rates"]
    if (report["status"] != "completed" or report["event"] != event
            or report["published_draft"] != str(checkpoint)
            or len(identities) != 128 or len(set(identities)) != 128
            or training["responses"] != 128
            or training["presentations"] != 128 * passes
            or training["optimizer_steps"] != 64 * passes
            or training["max_optimizer_steps_per_event"] is not None
            or recipe["passes_per_event"] != passes
            or recipe["learning_rate"] != learning_rate
            or not effective or any(value != learning_rate for value in effective)):
        raise ValueError(f"E{event} completed-event recipe/accounting check failed: {checkpoint}")
    return {"event": event, "checkpoint": str(checkpoint), "eligible_responses": len(identities),
            "passes": passes, "requested_learning_rate": learning_rate,
            "effective_learning_rates": effective, "presentations": training["presentations"],
            "optimizer_steps": training["optimizer_steps"]}


class DevelopmentObserver:
    """Measure a published boundary using the engine needed for the next pool."""

    def __init__(self, root, trial, *, include_parent=False, reference_policy="exact", completed_probes=None):
        self.root, self.trial = Path(root), trial
        self.include_parent = include_parent
        self.reference_policy = reference_policy
        self.completed_probes = completed_probes or {}
        if not isinstance(self.completed_probes, dict) or any(
                not isinstance(event, str) or not event.isdecimal() or int(event) < 1
                or not isinstance(paths, list) or any(not isinstance(path, str) for path in paths)
                for event, paths in self.completed_probes.items()):
            raise ValueError("Completed probes must map event numbers to explicit raw-record path lists.")

    def __call__(self, *, event, config, requests, destination, generator,
                 references, evaluation):
        from graduate.online.evaluation import evaluate_checkpoint

        training_check = check_completed_event(event, config) if event >= 4 else None
        if event < 5 and not (self.include_parent and event == 4):
            return
        receipt = self.root / "probes" / self.trial / f"E{event:02d}.json"
        if receipt.exists():
            previous = read_json(receipt)
            if previous["checkpoint"] != str(config.models.draft):
                raise ValueError("A probe identity was reused for a different checkpoint.")
            return  # A0's included E5 qualification is already measured.
        if evaluation is None:
            evaluation = evaluate_checkpoint(
                config, requests, destination, references=references, generator=generator,
                reference_policy=self.reference_policy,
                completed_records=self.completed_probes.get(str(event)),
            )
            result_path = destination / "result.json"
        else:
            result_path = Path(evaluation["records_path"]).parent / "result.json"
        if evaluation["status"] != "completed":
            raise ValueError("An incomplete development probe cannot select a checkpoint.")
        write_json(receipt, {"trial": self.trial, "event": event,
                            "checkpoint": str(config.models.draft),
                            "evaluation": str(result_path), "extra_generation_warmups": 0,
                            "reference_policy": evaluation.get("reference_policy", "exact"),
                            "reused_executions": evaluation.get("reused_executions", 0),
                            "new_executions": evaluation.get("new_executions", evaluation.get("valid_executions")),
                            "training_check": training_check})


def train(arguments):
    from graduate.online.workflow import run_online

    config = load_config(arguments.config)
    config = config.model_copy(update={"online": config.online.model_copy(update={
        "events": arguments.events or config.online.events,
        "resume_from": arguments.resume or config.online.resume_from,
        "output_dir": arguments.output_directory or config.online.output_dir,
    })})
    references = read_json(arguments.references) if arguments.references else None
    reference_policy = getattr(arguments, "reference_policy", "exact")
    completed_probes_path = getattr(arguments, "completed_probes", None)
    completed_probes = read_json(completed_probes_path) if completed_probes_path else None
    if completed_probes is not None and not arguments.observe:
        raise ValueError("Completed probe reuse requires an enabled development observer.")
    observer = (DevelopmentObserver(arguments.root, arguments.trial,
                                    include_parent=arguments.observe_parent,
                                    reference_policy=reference_policy, completed_probes=completed_probes)
                if arguments.observe else None)
    phase_guard = None
    if getattr(arguments, "phase_directory", None) is not None:
        from .phases import PhaseCoordinator
        phase_guard = PhaseCoordinator(
            arguments.phase_directory, worker_id=arguments.trial,
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            training_slots_per_gpu=arguments.training_slots,
        )
    result = run_online(config, recipe_fork=arguments.fork, event_observer=observer,
                        initial_references=references, phase_guard=phase_guard,
                        reference_policy=reference_policy, completed_evaluation_records=completed_probes)
    if result["status"] != "online_completed":
        raise RuntimeError(f"Training stopped before its declared endpoint: {result['status']}")
    return result


def evaluate(arguments):
    from graduate.feedback.collection import prepare_requests
    from graduate.feedback.requests import read_requests
    from graduate.online.evaluation import (
        check_reference_policy, compare_reference, evaluate_checkpoint, reference_input_errors,
    )
    from graduate.serving.engine import load_generator
    from graduate.training.checkpoint import preserve_training_rng

    config = load_config(arguments.config).with_draft(arguments.checkpoint)
    config = config.model_copy(update={"evaluation": config.evaluation.model_copy(update={
        "requests": arguments.panel, "repeats": 1,
    })})
    prepared = prepare_requests(config, read_requests(arguments.panel, role="evaluation"))
    references = read_json(arguments.references) if arguments.references else None
    reference_policy = getattr(arguments, "reference_policy", "exact")
    check_reference_policy(reference_policy)
    if references is not None:
        errors = reference_input_errors(prepared, references)
        if errors:
            raise ValueError(" ".join(errors))
    output = arguments.receipt.parent / "evaluation"
    loading_started = time.perf_counter()
    with preserve_training_rng():
        with load_generator(config, arguments.receipt.parent / "native") as generator:
            loading_seconds = time.perf_counter() - loading_started
            warmups = []
            write_json(arguments.receipt.parent / "warmups.json", warmups)
            for request, prompt in prepared[:arguments.warmups]:
                started = time.perf_counter()
                generated = generator.generate(prompt, capture=False)
                row = {"record_id": request.record_id, "prompt_ids": prompt,
                       "checkpoint": str(config.models.draft),
                       "response_ids": generated.response_ids,
                       "finish_reason": generated.finish_reason,
                       "trace": generated.trace, "output_tokens": len(generated.response_ids),
                       "verification_calls": len(generated.trace),
                       "accepted_draft_tokens": sum(block["accepted_draft_tokens"] for block in generated.trace),
                       "committed_progress": sum(block["committed_progress"] for block in generated.trace),
                       "native_generation_seconds": generated.native_generation_seconds,
                       "outer_seconds": time.perf_counter() - started}
                warmups.append(row)
                write_json(arguments.receipt.parent / "warmups.json", warmups)
                row.update(compare_reference(
                    row["response_ids"], row["finish_reason"],
                    references[request.record_id] if references is not None else None,
                    reference_policy=reference_policy,
                ))
                row["valid"] = not row["validation_errors"]
                write_json(arguments.receipt.parent / "warmups.json", warmups)
                if row["validation_errors"]:
                    raise ValueError("Warmup: " + " ".join(row["validation_errors"]))
            result = evaluate_checkpoint(config, prepared, output,
                                         references=references, generator=generator,
                                         reference_policy=reference_policy)
            measured = {row["record_id"]: row for row in read_json(result["records_path"])}
            for row in warmups:
                timed = read_json(measured[row["record_id"]]["raw_path"])
                if (row["response_ids"] != timed["response_ids"]
                        or row["finish_reason"] != timed["finish_reason"]):
                    row["valid"] = False
                    row["validation_errors"].append("Warmup output differs from the timed output of this checkpoint.")
            write_json(arguments.receipt.parent / "warmups.json", warmups)
            if any(not row["valid"] for row in warmups):
                raise ValueError("Warmup output differs from the timed output of this checkpoint.")
    return {"evaluation": str(output / "result.json"), "result": result,
            "loading_seconds": loading_seconds, "warmup_executions": len(warmups),
            "warmups_path": str(arguments.receipt.parent / "warmups.json"),
            "reference_policy": reference_policy}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--trial", default="PARENT")
    parser.add_argument("--fork", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--events", type=int)
    parser.add_argument("--observe", action="store_true")
    parser.add_argument("--observe-parent", action="store_true",
                        help="Qualification only: exercise the E4 observer before the first update.")
    parser.add_argument("--references", type=Path)
    parser.add_argument("--reference-policy", choices=("exact", "record"), default="exact")
    parser.add_argument("--completed-probes", type=Path,
                        help="Explicit event-to-raw-path lists for audited partial-probe reuse")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--phase-directory", type=Path)
    parser.add_argument("--training-slots", type=int, choices=(1, 2), default=1)
    arguments = parser.parse_args()
    arguments.receipt.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    receipt = {"status": "running", "action": arguments.action, "trial": arguments.trial,
               "started_epoch": started, "pid": os.getpid(),
               "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "execution_commit": os.environ["CIOD_EXECUTION_COMMIT"],
               "arguments": {key: str(value) if isinstance(value, Path) else value
                             for key, value in vars(arguments).items()}}
    write_json(arguments.receipt, receipt)
    try:
        receipt["result"] = train(arguments) if arguments.action == "train" else evaluate(arguments)
        receipt["status"] = "completed"
    except BaseException as error:
        receipt.update(status="failed", error={"type": type(error).__name__, "message": str(error)},
                       traceback=traceback.format_exc())
        raise
    finally:
        receipt.update(ended_epoch=time.time(), elapsed_seconds=time.time() - started)
        write_json(arguments.receipt, receipt)


if __name__ == "__main__":
    main()
