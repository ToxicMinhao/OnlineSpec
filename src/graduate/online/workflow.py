"""Collect, train and save complete events; evaluate on separate requests."""

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time

import torch

from graduate.training.batches import load_feedback_pool, read_feature_layout
from graduate.training.checkpoint import (
    preserve_training_rng, publish_checkpoint, read_checkpoint, read_recipe_fork,
    restore_recipe_fork, restore_training_state,
)
from graduate.training.continuation import FrozenPredictor
from graduate.training.predictor import PredictorHistory
from graduate.training.readout import bind_readout, label_transition, read_boundary
from graduate.feedback.requests import check_request_split, read_requests, restore_requests, serialize_requests
from graduate.online.evaluation import check_reference_policy, evaluate_checkpoint
from graduate.serving.engine import load_generator
from graduate.feedback.collection import collect_requests, prepare_requests
from graduate.storage import write_json
from graduate.training.trainer import make_optimizer, prepare_training, seed_training, train_event


@contextmanager
def _gpu_phase(phase_guard, name):
    """Release an optional external lease only after local CUDA work is quiet.

    The caller owns engine shutdown or parking model/Adam on CPU. Exceptions
    propagate inside the guard so its controller can retain a failed lease.
    The default path adds no CUDA operations or changes to training RNG.
    """
    if phase_guard is None:
        yield
        return
    with phase_guard(name):
        yield
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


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
                yield generator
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


def _check_initial_references(references, prepared_evaluation, retained=None):
    """Bind an external canonical panel without changing a resumed run's outputs."""
    if set(references) != {request.record_id for request, _ in prepared_evaluation}:
        raise ValueError("Initial reference identities differ from the evaluation panel.")
    fields = ("record_id", "prompt_ids", "response_ids", "finish_reason")
    for request, prompt in prepared_evaluation:
        reference = references[request.record_id]
        if (reference.get("record_id") != request.record_id
                or reference.get("prompt_ids") != prompt
                or any(name not in reference for name in fields)):
            raise ValueError(f"Initial reference input or output is incomplete for {request.record_id}.")
        if retained is not None:
            previous = retained.get(request.record_id)
            if previous is None or any(reference[name] != previous.get(name) for name in fields):
                raise ValueError(f"Initial reference changes the retained canonical output for {request.record_id}.")
    if retained is not None and set(retained) != set(references):
        raise ValueError("Initial reference identities differ from retained references.")


def run_online(config, *, recipe_fork=None, event_observer=None, initial_references=None,
               phase_guard=None, reference_policy="exact", completed_evaluation_records=None):
    """Run ordinary online learning, with explicit optional experiment hooks.

    recipe_fork names a complete parent and permits only LR/pass changes. The
    observer receives a published event's serving engine before the next
    collection, or the existing final evaluation to reuse. It receives no
    training state and must evaluate with capture=False. RNG is preserved even
    if it fails; ordinary callers have neither hook enabled. An optional
    phase_guard(name) supplies serving/training leases; its share() operation
    downgrades an exclusive probe engine for collection without restarting it.
    Normal callers use no coordinator and retain the original execution path.
    Reference policy and explicit partial-evaluation imports are operational
    inputs; neither changes saved training configuration or canonical outputs.
    """
    from graduate.training.model import load_model

    check_reference_policy(reference_policy)
    model = optimizer = None
    active_checkpoint = config.online.resume_from
    if recipe_fork is not None:
        recipe_fork = Path(recipe_fork)
        if active_checkpoint is not None and Path(active_checkpoint) != recipe_fork:
            raise ValueError("Recipe fork and resume pointer name different parents.")
        active_checkpoint = recipe_fork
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
        reader = read_recipe_fork if recipe_fork is not None else read_checkpoint
        recovery = reader(active_checkpoint, config)
        progress = recovery["progress"]
        prepared_requests = restore_requests(progress["feedback_inputs"])
        prepared_evaluation = restore_requests(progress["evaluation_inputs"])
        active_draft = active_checkpoint

    # Older recoveries embedded full reports. Keep compact event identities;
    # inputs, canonical references and predictor history stay in recovery.
    progress["events"] = [{
        "event": event["event"], "published_draft": event["published_draft"],
        "result_path": event["result_path"],
        "predictor_training": ({"history_path": event["predictor_training"]["history_path"]}
                               if event.get("predictor_training") else None),
    } for event in progress["events"]]
    if progress["initial_evaluation"] is not None:
        previous = progress["initial_evaluation"]
        progress["initial_evaluation"] = {"references": previous["references"],
                                          "result_path": previous.get("result_path")}
    if initial_references is not None:
        retained = (progress["initial_evaluation"]["references"]
                    if progress["initial_evaluation"] is not None else None)
        _check_initial_references(initial_references, prepared_evaluation, retained)

    completed_before = len(progress["events"])
    remaining_events = config.online.events - completed_before
    remaining_requests = len(prepared_requests) - progress["request_offset"]
    if remaining_events < 0 or remaining_requests < remaining_events * config.training.responses_per_event:
        raise ValueError("Not enough requests for the configured remaining events, or event limit precedes recovery.")

    history = None
    if config.predictor_training is not None:
        if active_checkpoint is None:
            history = PredictorHistory(config.objective.predictor)
        else:
            history = PredictorHistory.from_dict(recovery["predictor_history"])
            expected = [f"D{event['event']}" for event in progress["events"]]
            if (history.initial != config.objective.predictor or history.seed_transitions
                    or [item["transition"] for item in history.transitions] != expected
                    or [fit["for_event"] for fit in history.fits] != [event["event"] for event in progress["events"]]):
                raise ValueError("Predictor history does not match the restored run and completed events.")
    predictor_parameters = history.candidate if history is not None else config.objective.predictor
    predictor = FrozenPredictor(predictor_parameters) if predictor_parameters is not None else None

    layout = read_feature_layout(config)
    run_dir = config.online.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True)
    write_json(run_dir / "inputs.json", {
        "configuration": config.model_dump(mode="json"),
        "requests": progress["feedback_inputs"], "evaluation_requests": progress["evaluation_inputs"],
        "resumed_from": str(active_checkpoint) if active_checkpoint else None,
        "recipe_fork": str(recipe_fork) if recipe_fork else None,
        "reference_policy": reference_policy,
    })
    if active_checkpoint is not None:
        with _gpu_phase(phase_guard, "training"):
            restored_config = config.with_draft(active_checkpoint)
            model = load_model(restored_config, "cpu")
            optimizer = make_optimizer(model, config.training)
            # Model construction can consume RNG. Restore only after it has finished.
            if recipe_fork is None:
                restore_training_state(model, optimizer, recovery)
            else:
                restore_recipe_fork(model, optimizer, recovery, config.training)
            del recovery

    started = time.perf_counter()
    result = {"status": "running", "output_directory": str(run_dir), "events": progress["events"],
              "resumed_from": str(active_checkpoint) if active_checkpoint else None,
              "reference_policy": reference_policy}
    initial_evaluation = progress["initial_evaluation"]
    if initial_evaluation is not None:
        result["initial_evaluation_path"] = initial_evaluation.get("result_path")

    def save_phase(phase):
        result["phase"] = phase
        write_json(run_dir / "result.json", result)

    def observe(event, serving_config, generator, evaluation=None):
        if event_observer is None:
            return
        # Copies prevent an observer from modifying the restored input stream
        # or canonical outputs. Evaluation's engine is deliberately borrowed.
        with preserve_training_rng():
            event_observer(
                event=event, config=serving_config,
                requests=deepcopy(prepared_evaluation),
                destination=run_dir / f"evaluation-event-{event:03d}",
                generator=generator,
                references=deepcopy(progress["initial_evaluation"]["references"]),
                evaluation=deepcopy(evaluation),
            )

    for event_index in range(completed_before + 1, config.online.events + 1):
        if progress["request_offset"] == len(prepared_requests):
            result.update(status="incomplete_feedback", pending_responses=0)
            break
        event_dir = run_dir / f"event-{event_index:03d}"
        event_dir.mkdir()
        # Keep one predictor fixed through startup, readouts and this event's
        # training. The first event uses C+K+PAIR until a valid fit is available.
        predictor_used = history.version if history is not None else ("imported" if predictor else None)
        event_config = config
        if history is not None:
            event_config = config.model_copy(update={
                "objective": config.objective.model_copy(update={
                    "continuation": "adapt" if predictor is not None else "none",
                    "predictor": history.candidate,
                }),
                "predictor_training": None,  # Observation scheduling stays in this loop.
            })
        serving_config = config.with_draft(active_draft)
        result.update(current_event=event_index, active_draft=str(active_draft))
        save_phase("serving_startup")
        # One owner for adjacent operations on the same checkpoint. Its context
        # exits before loading feedback or moving any training state onto CUDA.
        with _gpu_phase(phase_guard, "serving"), preserve_training_rng():
            with collection_engine(serving_config, event_dir) as generator:
                existing_evaluation = None
                if progress["initial_evaluation"] is None:
                    save_phase("initial_evaluation")
                    initial_evaluation = evaluate_checkpoint(
                        serving_config, prepared_evaluation, run_dir / "evaluation-initial",
                        generator=generator, references=initial_references,
                        reference_policy=reference_policy,
                    )
                    result["initial_evaluation_path"] = str(run_dir / "evaluation-initial/result.json")
                    progress["initial_evaluation"] = {
                        "result_path": result["initial_evaluation_path"],
                        "references": json.loads(Path(initial_evaluation["references_path"]).read_text()),
                    }
                    existing_evaluation = initial_evaluation
                if event_observer is not None:
                    save_phase("event_observer")
                    observe(event_index - 1, serving_config, generator, existing_evaluation)
                if phase_guard is not None:
                    phase_guard.share()
                save_phase("collection")
                collection = collect_requests(
                    serving_config, prepared_requests[progress["request_offset"]:], event_dir / "collection",
                    generator=generator, feedback_limit=config.training.responses_per_event,
                )
        progress["request_offset"] += collection["consumed_requests"]
        if collection["training_responses"] < config.training.responses_per_event:
            # Preserve the partial pool. Never silently shrink an update event.
            result.update(status="incomplete_feedback",
                          pending_collection_path=str(event_dir / "collection/result.json"))
            break

        with _gpu_phase(phase_guard, "training"):
            feedback = load_feedback_pool(Path(collection["feedback_manifest"]), layout)
            save_phase("training")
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
                save_phase("training_startup")
                startup = prepare_training(model, feedback, event_config, predictor)
                startup["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
                write_json(event_dir / "training_startup.json", startup)
                torch.cuda.reset_peak_memory_stats()
            observations = None
            if history is not None:
                save_phase("predictor_before")
                observation_dir = event_dir / "predictor"
                observation_dir.mkdir()
                bindings = bind_readout(model, feedback, config.predictor_training, event=event_index)
                write_json(observation_dir / "bindings.json", bindings)
                before = read_boundary(
                    model, feedback, bindings, observation_dir / "before.json",
                    chunk_blocks=config.training.projection_chunk_blocks, predictor=predictor,
                    collect_features=True,
                )
                before["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            save_phase("training")
            effective_learning_rates = [float(group["lr"]) for group in optimizer.param_groups]
            recipe = {
                "learning_rate": config.training.learning_rate,
                "effective_learning_rates": effective_learning_rates,
                "passes_per_event": config.training.passes_per_event,
                "starting_optimizer_steps": progress["optimizer_steps"],
                "starting_presentations": progress["presentations"],
            }
            write_json(event_dir / "training_recipe.json", recipe)
            training = train_event(
                model, optimizer, feedback, event_config, event_dir / "presentations.jsonl",
                predictor=predictor,
                starting_optimizer_step=progress["optimizer_steps"],
                starting_presentation=progress["presentations"],
            )
            progress["optimizer_steps"] += training["optimizer_steps"]
            progress["presentations"] += training["presentations"]
            peak_training_bytes = torch.cuda.max_memory_allocated()
            if history is not None:
                torch.cuda.reset_peak_memory_stats()
                save_phase("predictor_after_and_fit")
                after = read_boundary(
                    model, feedback, bindings, observation_dir / "after.json",
                    chunk_blocks=config.training.projection_chunk_blocks,
                )
                after["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
                fit = history.add_transition(
                    f"D{event_index}", label_transition(before, after), next_event=event_index,
                    event=event_index, predictor_used=predictor_used,
                    optimizer_steps=training["optimizer_steps"], selected_responses=len(bindings),
                )
                history_path = observation_dir / "history.json"
                write_json(history_path, history.to_dict())
                observations = {"history_path": str(history_path), "predictor_used": predictor_used,
                                "next_predictor_version": history.version,
                                "before_seconds": before["seconds"], "after_seconds": after["seconds"],
                                "before_peak_cuda_bytes": before["peak_cuda_bytes"],
                                "after_peak_cuda_bytes": after["peak_cuda_bytes"],
                                "before_work": before["work"], "after_work": after["work"], "fit": fit}
                write_json(observation_dir / "result.json", observations)
                del before, after
                # The completed labels can affect only the following event.
                predictor = FrozenPredictor(history.candidate) if history.candidate is not None else None
            del feedback

            save_phase("publication")
            checkpoint_path = event_dir / "checkpoint"
            event = {
                "event": event_index, "status": "publication_pending",
                "predictor_event_index": event_index - 1,
                "predictor_used": predictor_used,
                "training_objective": event_config.objective.continuation,
                "serving_path": str(event_dir / "serving.json"),
                "collection_path": str(event_dir / "collection/result.json"), "training": training,
                "recipe": recipe,
                "draft_used_for_collection": str(serving_config.models.draft),
                "published_draft": str(checkpoint_path), "result_path": str(event_dir / "result.json"),
                "training_activation_seconds": training_activation_seconds,
                "training_startup_path": str(event_dir / "training_startup.json") if startup else None,
                "predictor_training_path": str(observation_dir / "result.json") if observations else None,
                "peak_training_cuda_bytes": peak_training_bytes,
                "cumulative_presentations": progress["presentations"],
                "cumulative_optimizer_steps": progress["optimizer_steps"],
                "publication_and_offload_seconds": None,
            }
            # Recovery points here, so persist completed work before committing it.
            # A crash during publication leaves the cost explicitly unknown.
            write_json(event_dir / "result.json", event)
            progress["events"].append({
                "event": event_index, "published_draft": str(checkpoint_path),
                "result_path": event["result_path"],
                "predictor_training": {"history_path": str(history_path)} if observations else None,
            })
            publication_started = time.perf_counter()
            with preserve_training_rng():
                move_training_state(model, optimizer, "cpu")
                gc.collect()
                torch.cuda.empty_cache()
                active_checkpoint = publish_checkpoint(
                    model, optimizer, config, progress, checkpoint_path,
                    predictor_history=history.to_dict() if history is not None else None,
                )
            active_draft = active_checkpoint
            event["publication_and_offload_seconds"] = time.perf_counter() - publication_started
            event["status"] = "completed"
            write_json(event_dir / "result.json", event)
            write_json(run_dir / "result.json", result)
            print(f"Event {event_index} complete: {progress['optimizer_steps']} cumulative AdamW steps; "
                  f"checkpoint {active_checkpoint}", flush=True)
    else:
        # Evaluation uses only tokens/traces: no capture, feedback packets or updates.
        save_phase("final_evaluation")
        final_config = config.with_draft(active_draft)
        with _gpu_phase(phase_guard, "serving"), preserve_training_rng():
            final_evaluation = evaluate_checkpoint(
                final_config, prepared_evaluation, run_dir / "evaluation-final",
                references=progress["initial_evaluation"]["references"],
                reference_policy=reference_policy,
                completed_records=(completed_evaluation_records or {}).get(str(len(progress["events"]))),
            )
            observe(len(progress["events"]), final_config, None, final_evaluation)
        result["final_evaluation_path"] = str(run_dir / "evaluation-final/result.json")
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
    return result
