"""Collect real requests into the feedback format already consumed by training."""

from datetime import datetime, timezone
import time

from transformers import AutoTokenizer

from graduate.feedback.requests import serialize_requests
from graduate.feedback.records import ResponseRecord
from graduate.storage import write_json


def prepare_requests(config, requests):
    """Render once, before either collection or online training starts."""
    tokenizer = AutoTokenizer.from_pretrained(config.models.target, local_files_only=True)
    # Tokenize once. Neither feedback preparation nor training retokenizes answers.
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": request.prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_dict=False,
    ) for request in requests]
    for prompt in prompts:
        if len(prompt) > config.serving.max_prompt_tokens:
            raise ValueError("Prompt plus output allowance exceeds SGLang's native prompt/output limits.")

    return list(zip(requests, prompts))


def collect_requests(config, prepared_requests, run_dir, *, generator, feedback_limit):
    """Consume requests in order until the eligible pool is full or inputs end.

    Each event owns its directory and manifest; later events cannot replace
    the packets bound to this training window. The caller owns the engine and
    closes it before training; initial evaluation may use it first.
    """
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True)
    write_json(run_dir / "inputs.json", {
        "configuration": config.model_dump(mode="json"),
        "requests": serialize_requests(prepared_requests),
        "feedback_limit": feedback_limit,
    })
    stop_ids = generator.stop_token_ids
    manifest, outcomes = [], []
    write_json(run_dir / "outcomes.json", outcomes)
    write_json(run_dir / "manifest.json", manifest)
    for index, (request, prompt) in enumerate(prepared_requests):
        request_dir = run_dir / f"{index:04d}"
        request_dir.mkdir()
        generation_started = time.perf_counter()
        generated = generator.generate(prompt, capture=True)
        collection_seconds = time.perf_counter() - generation_started
        # Save the native observations before training-packet validation.
        write_json(request_dir / "generation.json", {
            "request_id": request.record_id, "purpose": request.role,
            "prompt_ids": prompt, "response_ids": generated.response_ids,
            "finish_reason": generated.finish_reason, "trace": generated.trace,
            "prefill_forwards": generated.prefill_forwards,
            "runtime": generator.runtime, "collection_seconds": collection_seconds,
            "native_generation_seconds": generated.native_generation_seconds,
        })
        preparation_started = time.perf_counter()
        record = ResponseRecord(
            record_id=f"{session}:{request.record_id}", session_id=session,
            request_index=index, checkpoint_id=str(config.models.draft),
            purpose="serving", prompt_ids=prompt, response_ids=generated.response_ids,
            finish_reason=generated.finish_reason, stop_token_ids=stop_ids,
            max_new_tokens=config.serving.max_new_tokens,
            metadata={"request_id": request.record_id, "runtime": generator.runtime},
        )
        eligible = record.eligible_anchor_count > 0
        response_path, features_path = request_dir / "response.json", request_dir / "features.pt"
        write_json(response_path, record.model_dump(mode="json"))
        generated.capture.save(record, features_path)
        if eligible:
            manifest.append({"response": str(response_path), "features": str(features_path)})
        outcomes.append({
            "request_id": request.record_id, "role": request.role,
            "output_tokens": len(generated.response_ids), "finish_reason": generated.finish_reason,
            "verification_calls": len(generated.trace),
            "accepted_draft_tokens": sum(row["accepted_draft_tokens"] for row in generated.trace),
            "training_eligible": eligible,
            "status": "saved" if eligible else "no_training_anchors",
            "generation_path": str(request_dir / "generation.json"),
            "preparation_path": str(request_dir / "preparation.json"),
            "feedback_preparation_seconds": time.perf_counter() - preparation_started,
            "collection_seconds": collection_seconds,
            # Keep generation-only timing above; this includes packet preparation/RPC.
            "total_collection_seconds": time.perf_counter() - generation_started,
        })
        write_json(run_dir / "outcomes.json", outcomes)
        write_json(run_dir / "manifest.json", manifest)
        print(f"Saved {request.record_id}: {len(generated.response_ids)} tokens, {outcomes[-1]['status']}", flush=True)
        if len(manifest) == feedback_limit:
            break

    result = {
        "status": "collection_completed", "consumed_requests": len(outcomes),
        "outcomes_path": str(run_dir / "outcomes.json"),
        "training_responses": len(manifest), "feedback_manifest": str(run_dir / "manifest.json"),
        "output_directory": str(run_dir),
        "engine_ownership": "caller; startup and shutdown recorded by online loop",
        "peak_cuda_bytes": generator.peak_cuda_bytes, "peak_scope": "shared engine lifetime",
        "optimizer_steps": 0,
        "timing_scope": "local collection including feature capture; not an A800 serving benchmark",
    }
    write_json(run_dir / "result.json", result)
    return result
