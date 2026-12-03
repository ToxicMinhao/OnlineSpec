"""Continuous optimizer state, shuffled passes and separately normalized responses."""

import json
import random
import time

import numpy as np
import torch

from graduate.training.checkpoint import preserve_training_rng
from graduate.training.objective import response_loss


def seed_training(seed):
    """Seed once before model construction, never between responses or passes."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(model, settings):
    # Native BF16 parameters imply BF16 Adam moments; there are no master weights.
    return torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=settings.learning_rate, weight_decay=settings.weight_decay,
    )


def prepare_training(model, feedback, config, predictor):
    """Warm compiled backward on two responses, without taking an AdamW step.

    Match the A800 startup policy before the first update in a new process.
    Keep compiler caches warm, but restore scientific state and discard gradients.
    The native training forward builds fresh block masks and uses no KV cache.
    """
    if len(feedback) < 2:
        raise ValueError("Compiler startup requires at least two feedback responses.")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("Training startup requires empty gradient accumulation.")
    modes = [(module, module.training) for module in model.modules()]
    buffers = [(buffer, buffer.detach().clone()) for buffer in model.buffers()]
    device = next(model.parameters()).device
    started = time.perf_counter()
    forwards = backwards = 0
    try:
        with preserve_training_rng():
            model.train()
            for response in feedback[:2]:
                blocks = model(response)
                forwards += 1
                loss, metrics = response_loss(
                    blocks.hidden, blocks.teacher_hidden, blocks.labels, blocks.weights,
                    model.lm_head, response.stop_token_ids, config.objective,
                    config.training.projection_chunk_blocks, predictor,
                )
                (loss / config.training.accumulation_steps).backward()
                backwards += 1
                del loss, metrics, blocks
    finally:
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for buffer, original in buffers:
                buffer.copy_(original)
        for module, training in modes:
            module.training = training
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {"forwards": forwards, "backwards": backwards, "optimizer_steps": 0,
            "seconds": time.perf_counter() - started}


def train_event(model, optimizer, feedback, config, log_path, *, predictor,
                starting_optimizer_step=0, starting_presentation=0):
    """Train the supplied model in place; publication is a separate later step.

    Prepared feedback stays on CPU. The model moves one response at a time to
    its device and draws fresh anchors from that response's complete context.
    """
    settings = config.training
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    available_presentations = len(feedback) * settings.passes_per_event
    step_limit = settings.max_optimizer_steps_per_event
    total_presentations = (available_presentations if step_limit is None
                           else step_limit * settings.accumulation_steps)
    if total_presentations > available_presentations:
        raise ValueError("The optimizer step limit exceeds the available response presentations.")
    # A partial accumulation window silently changes the effective batch size.
    if total_presentations % settings.accumulation_steps:
        raise ValueError("Training must end on a complete accumulation window.")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    presentation = 0
    optimizer_steps = 0
    started = time.perf_counter()
    with log_path.open("w") as log:
        for pass_index in range(settings.passes_per_event):
            # A cap must not consume the next pass's shuffle or any unused forward.
            if presentation == total_presentations:
                break
            response_order = torch.randperm(len(feedback)).tolist()
            for response_index in response_order:
                response = feedback[response_index]
                blocks = model(response)  # Sample anchors and run complete draft blocks.
                loss, metrics = response_loss(
                    blocks.hidden, blocks.teacher_hidden, blocks.labels, blocks.weights,
                    model.lm_head, response.stop_token_ids, config.objective,
                    settings.projection_chunk_blocks, predictor,
                )
                # Mean of response losses, not one mean over pooled token weights.
                (loss / settings.accumulation_steps).backward()
                presentation += 1
                # Copy floating scalars together; anchors stay integer IDs.
                values = torch.stack((loss.detach(), *metrics.values())).cpu().tolist()
                row = {
                    "pass": pass_index + 1, "presentation": presentation,
                    "cumulative_presentation": starting_presentation + presentation,
                    "record_id": response.record_id,
                    "anchors": blocks.anchors.detach().cpu().tolist()[0],
                    "loss": values[0],
                    **dict(zip(metrics, values[1:])),
                }
                if presentation % settings.accumulation_steps == 0:
                    # A NaN gradient need not raise during backward or Adam.
                    # Check here, once, as part of the already required clipping.
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        trainable_parameters, settings.max_grad_norm, error_if_nonfinite=True,
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1
                    row.update(optimizer_step=optimizer_steps, gradient_norm=gradient_norm.item())
                row["cumulative_optimizer_step"] = starting_optimizer_step + optimizer_steps
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(f"pass {pass_index + 1}, response {presentation}/{total_presentations}, "
                      f"loss {row['loss']:.6f}, optimizer steps {optimizer_steps}", flush=True)
                # Do not keep the previous response's graph alive into the next forward.
                del loss, metrics, blocks
                if presentation == total_presentations:
                    break

    return {
        "responses": len(feedback), "presentations": presentation,
        "optimizer_steps": optimizer_steps,
        "available_presentations": available_presentations,
        "max_optimizer_steps_per_event": step_limit,
        "cumulative_presentation": starting_presentation + presentation,
        "cumulative_optimizer_step": starting_optimizer_step + optimizer_steps,
        "training_seconds": time.perf_counter() - started,
    }
