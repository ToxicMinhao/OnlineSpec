"""Collect, train and save complete events; evaluate on separate requests."""

from contextlib import contextmanager
from datetime import datetime, timezone
import gc
from pathlib import Path
import time

import torch

from graduate.training.batches import load_feedback_pool, read_feature_layout
from graduate.training.checkpoint import (
    preserve_training_rng, publish_checkpoint, read_checkpoint, restore_training_state,
)
from graduate.feedback.requests import check_request_split, read_requests, restore_requests, serialize_requests
from graduate.online.evaluation import evaluate_checkpoint
from graduate.serving.engine import load_generator
from graduate.feedback.collection import collect_requests, prepare_requests
from graduate.storage import write_json
from graduate.training.trainer import make_optimizer, prepare_training, seed_training, train_event


def move_training_state(model, optimizer, device):
    """Let serving and training share one GPU without recreating AdamW."""
    parameters = tuple(model.parameters())
    model.to(device)
    if any(before is not after for before, after in zip(parameters, model.parameters())):
        raise RuntimeError("Device transfer replaced a parameter still owned by AdamW.")
    for state in optimizer.state.values():
        for name, value in state.items():
            # Noncapturable AdamW keeps its scalar step counter on CPU.
            if name != "step" and isinstance(value, torch.Tensor):
                state[name] = value.to(device)


@contextmanager
def collection_engine(config, event_dir):
    """Own the shared serving lifetime and record costs once, including failures."""
    serving = {"checkpoint": str(config.models.draft), "status": "loading"}
    receipt = event_dir / "serving.json"
    write_json(receipt, serving)
    loading_started = time.perf_counter()
    shutdown_started = None
    try:
        try:
            generator = load_generator(config, event_dir / "native")
        finally:
            serving["loading_seconds"] = time.perf_counter() - loading_started
        with generator:
            serving["status"] = "active"
            write_json(receipt, serving)
            try:
                yield generator, serving
            finally:
                serving["status"] = "awaiting_shutdown"
                write_json(receipt, serving)
                shutdown_started = time.perf_counter()
        serving["status"] = "closed"
    except BaseException as error:
        # Preserve the original exception; saving evidence does not retry work.
        serving.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        if shutdown_started is not None:
            serving["shutdown_seconds"] = time.perf_counter() - shutdown_started
        write_json(receipt, serving)


def run_online(config):
    """Resume only completed events; partial-event artifacts remain untouched."""
    from graduate.training.model import load_model

    model = optimizer = None
    active_checkpoint = config.online.resume_from
    if active_checkpoint is None:
        requests = read_requests(config.collection.requests)
        evaluation_requests = read_requests(config.evaluation.requests, role="evaluation")
        check_request_split(requests, evaluation_requests)
        # Both roles use one tokenizer; their ordered inputs remain separate.
        prepared_inputs = prepare_requests(config, requests + evaluation_requests)
        prepared_requests = prepared_inputs[:len(requests)]
        prepared_evaluation = prepared_inputs[len(requests):]
        progress = {
            "events": [], "request_offset": 0, "presentations": 0, "optimizer_steps": 0,
            "feedback_inputs": serialize_requests(prepared_requests),
            "evaluation_inputs": serialize_requests(prepared_evaluation),
            "initial_evaluation": None,
        }
        active_draft = config.models.draft
    else:
        recovery = read_checkpoint(active_checkpoint, config)
        progress = recovery["progress"]
        prepared_requests = restore_requests(progress["feedback_inputs"])
        prepared_evaluation = restore_requests(progress["evaluation_inputs"])
        active_draft = active_checkpoint

    completed_before = len(progress["events"])
    remaining_events = config.online.events - completed_before
    remaining_requests = len(prepared_requests) - progress["request_offset"]
    if remaining_events < 0 or remaining_requests < remaining_events * config.training.responses_per_event:
        raise ValueError("Not enough requests for the configured remaining events, or event limit precedes recovery.")

    layout = read_feature_layout(config)
    run_dir = config.online.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True)
    write_json(run_dir / "inputs.json", {
        "configuration": config.model_dump(mode="json"),
        "requests": progress["feedback_inputs"], "evaluation_requests": progress["evaluation_inputs"],
        "resumed_from": str(active_checkpoint) if active_checkpoint else None,
    })
    if active_checkpoint is not None:
        restored_config = config.with_draft(active_checkpoint)
        model = load_model(restored_config, "cpu")
        optimizer = make_optimizer(model, config.training)
        # Model construction can consume RNG. Restore only after it has finished.
        restore_training_state(model, optimizer, recovery)
        del recovery

    started = time.perf_counter()
    result = {"status": "running", "output_directory": str(run_dir), "events": progress["events"],
              "resumed_from": str(active_checkpoint) if active_checkpoint else None}
    result["initial_evaluation"] = progress["initial_evaluation"]

    for event_index in range(completed_before + 1, config.online.events + 1):
        if progress["request_offset"] == len(prepared_requests):
            result.update(status="incomplete_feedback", pending_responses=0)
            break
        event_dir = run_dir / f"event-{event_index:03d}"
        event_dir.mkdir()
        serving_config = config.with_draft(active_draft)
        result.update(phase="serving_startup", current_event=event_index, active_draft=str(active_draft))
        write_json(run_dir / "progress.json", result)
        # One owner for adjacent operations on the same checkpoint. Its context
        # exits before loading feedback or moving any training state onto CUDA.
        with preserve_training_rng():
            with collection_engine(serving_config, event_dir) as (generator, serving):
                if progress["initial_evaluation"] is None:
                    result["phase"] = "initial_evaluation"
                    write_json(run_dir / "progress.json", result)
                    progress["initial_evaluation"] = evaluate_checkpoint(
                        serving_config, prepared_evaluation, run_dir / "evaluation-initial",
                        generator=generator,
                    )
                    result["initial_evaluation"] = progress["initial_evaluation"]
                result["phase"] = "collection"
                write_json(run_dir / "progress.json", result)
                collection = collect_requests(
                    serving_config, prepared_requests[progress["request_offset"]:], event_dir / "collection",
                    generator=generator, feedback_limit=config.training.responses_per_event,
                )
        progress["request_offset"] += len(collection["requests"])
        if collection["training_responses"] < config.training.responses_per_event:
            # Preserve the partial pool. Never silently shrink an update event.
            result.update(status="incomplete_feedback", pending_collection=collection)
            break

        feedback = load_feedback_pool(Path(collection["feedback_manifest"]), layout)
        result["phase"] = "training"
        write_json(run_dir / "progress.json", result)
        activation_started = time.perf_counter()
        if model is None:
            seed_training(config.training.seed)
            model = load_model(config, "cuda")
            optimizer = make_optimizer(model, config.training)
        else:
            move_training_state(model, optimizer, "cuda")
        torch.cuda.reset_peak_memory_stats()
        training_activation_seconds = time.perf_counter() - activation_started

        startup = None
        if event_index == completed_before + 1:
            # New process, including resume: match A800's disposable compiler
            # startup before measuring or applying the first real update.
            result["phase"] = "training_startup"
            write_json(run_dir / "progress.json", result)
            startup = prepare_training(model, feedback, config)
            startup["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
            write_json(event_dir / "training_startup.json", startup)
            torch.cuda.reset_peak_memory_stats()
        result["phase"] = "training"
        write_json(run_dir / "progress.json", result)
        training = train_event(
            model, optimizer, feedback, config, event_dir / "presentations.jsonl",
            starting_optimizer_step=progress["optimizer_steps"],
            starting_presentation=progress["presentations"],
        )
        progress["optimizer_steps"] += training["optimizer_steps"]
        progress["presentations"] += training["presentations"]
        peak_training_bytes = torch.cuda.max_memory_allocated()
        del feedback

        result["phase"] = "publication"
        write_json(run_dir / "progress.json", result)
        checkpoint_path = event_dir / "checkpoint"
        event = {
            "event": event_index, "serving": serving, "collection": collection, "training": training,
            "draft_used_for_collection": str(serving_config.models.draft),
            "published_draft": str(checkpoint_path), "result_path": str(event_dir / "result.json"),
            "training_activation_seconds": training_activation_seconds,
            "training_startup": startup,
            "peak_training_cuda_bytes": peak_training_bytes,
            "cumulative_presentations": progress["presentations"],
            "cumulative_optimizer_steps": progress["optimizer_steps"],
        }
        progress["events"].append(event)
        publication_started = time.perf_counter()
        with preserve_training_rng():
            move_training_state(model, optimizer, "cpu")
            gc.collect()
            torch.cuda.empty_cache()
            active_checkpoint = publish_checkpoint(model, optimizer, config, progress, checkpoint_path)
        active_draft = active_checkpoint
        event["publication_and_offload_seconds"] = time.perf_counter() - publication_started
        write_json(event_dir / "result.json", event)
        write_json(run_dir / "progress.json", result)
        print(f"Event {event_index} complete: {progress['optimizer_steps']} cumulative AdamW steps; "
              f"checkpoint {active_checkpoint}", flush=True)
    else:
        # Evaluation uses only tokens/traces: no capture, feedback packets or updates.
        result["phase"] = "final_evaluation"
        write_json(run_dir / "progress.json", result)
        final_config = config.with_draft(active_draft)
        with preserve_training_rng():
            result["final_evaluation"] = evaluate_checkpoint(
                final_config, prepared_evaluation, run_dir / "evaluation-final",
                references=progress["initial_evaluation"]["references"],
            )
        result["status"] = "online_completed"

    result.update(
        phase="stopped", completed_events=len(progress["events"]),
        executed_events=len(progress["events"]) - completed_before,
        consumed_requests=progress["request_offset"],
        unconsumed_requests=len(prepared_requests) - progress["request_offset"],
        cumulative_presentations=progress["presentations"],
        cumulative_optimizer_steps=progress["optimizer_steps"],
        final_draft=str(active_draft), elapsed_seconds=time.perf_counter() - started,
        recovery=str(active_checkpoint) if active_checkpoint else None,
    )
    write_json(run_dir / "result.json", result)
    write_json(run_dir / "progress.json", result)
    return result
