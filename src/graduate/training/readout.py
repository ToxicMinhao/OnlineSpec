"""Matched draft observations for causal predictor examples, without training.

The PR74 readout uses full draft blocks, eight-block BF16 head projections,
then CPU FP32 features. Only compact observations survive each projection.
"""

from contextlib import contextmanager
import time

import numpy as np
import torch

from graduate.storage import write_json
from graduate.training.checkpoint import preserve_training_rng
from graduate.training.continuation import canonical_margins, continuation_features
from graduate.training.objective import proposal_masks
from graduate.training.trainer import seed_training


CACHE_FIELDS = ("_cached_block_mask", "_cached_seq_len", "_cached_bsz",
                "max_seq_len_cached", "original_max_seq_len")


@contextmanager
def preserve_readout_state(model):
    """Restore RNG, mixed train/eval modes, rotary buffers and attention caches."""
    modules = list(model.modules())
    modes = [module.training for module in modules]
    buffers = [dict(module._buffers) for module in modules]
    values = [(buffer, buffer.detach().clone()) for buffer in model.buffers()]
    nonpersistent = [set(module._non_persistent_buffers_set) for module in modules]
    caches = [{key: getattr(module, key) for key in CACHE_FIELDS if hasattr(module, key)}
              for module in modules]
    parameters = [(parameter, parameter._version, parameter.grad) for parameter in model.parameters()]
    try:
        with preserve_training_rng(), torch.no_grad():
            model.eval()
            yield
    finally:
        with torch.no_grad():
            for module, mode, saved, names, cached in zip(modules, modes, buffers, nonpersistent, caches):
                module.training = mode
                module._buffers.clear()
                module._buffers.update(saved)
                module._non_persistent_buffers_set = names
                for key in CACHE_FIELDS:
                    if key in cached:
                        setattr(module, key, cached[key])
                    elif hasattr(module, key):
                        delattr(module, key)
            for buffer, original in values:
                buffer.copy_(original)
    if any(parameter._version != version or parameter.grad is not gradient
           for parameter, version, gradient in parameters):
        raise RuntimeError("A predictor readout changed draft parameters or training gradients.")


def bind_readout(model, feedback, settings, *, event):
    """Select responses independently of results; sample their anchors only once.

    The same-size event sequence consumes a dedicated PCG64 stream. Small F5
    pools use all available responses and are explicitly a shorter-horizon check.
    """
    chooser = np.random.Generator(np.random.PCG64(settings.seed))
    for _ in range(event):
        indices = sorted(chooser.choice(len(feedback), min(settings.responses, len(feedback)), replace=False).tolist())
    device = next(model.parameters()).device
    bindings = []
    with preserve_training_rng(), torch.no_grad():
        seed_training(settings.seed + event)
        for index in indices:
            response = feedback[index]
            mask = response.loss_mask.to(device)
            available = int(((mask[:, :-1] > .5) & (mask[:, 1:] > .5)).sum())
            anchors = []
            if available:
                starts, keep = model._sample_anchor_positions(
                    mask.shape[-1], mask, device, max_valid_anchors=min(settings.anchors, available),
                )
                anchors = starts[keep].cpu().tolist()
            bindings.append({"response_index": index, "record_id": response.record_id, "anchors": anchors})
    return bindings


def forecast_followers(observation, predictor=None):
    """Extract pre-event examples, with forecasts only when a predictor exists."""
    blocks = observation["blocks"]
    if not blocks:
        return []
    labels = torch.tensor([block["labels"] for block in blocks])
    valid = torch.tensor([block["valid"] for block in blocks])
    matches = torch.tensor([block["proposals"] for block in blocks]) == labels
    errors = valid & ~matches
    first_error = errors & (errors.long().cumsum(-1) == 1)
    margins = torch.tensor([block["margins"] for block in blocks], dtype=torch.float32)
    evidence = continuation_features(margins, matches, valid, first_error)
    probability = None
    if predictor is not None:
        probability = torch.zeros_like(margins)
        # Retain the source's separate HIGH and LOW predictor batches.
        probability[evidence.high_eligible] = predictor(evidence.features[evidence.high_eligible])
        probability[evidence.low_eligible] = predictor(evidence.features[evidence.low_eligible])
    rows = []
    for block, position in (evidence.high_eligible | evidence.low_eligible).nonzero().tolist():
        rows.append({
            "record_id": observation["record_id"], "anchor": blocks[block]["anchor"],
            "position": position, "role": "HIGH" if evidence.high_eligible[block, position] else "LOW",
            "features": evidence.features[block, position].tolist(),
            "probability_before": float(probability[block, position]) if probability is not None else None,
        })
    return rows


def read_boundary(model, feedback, bindings, output, *, chunk_blocks,
                  predictor=None, collect_features=False):
    """Read a boundary, optionally collecting pre-event predictor examples.

    No optimizer, backward, teacher forward or serving generation is involved.
    Bindings and existing feedback supply identical conditioning at both ends.
    collect_features also works before the first predictor is fitted; absent
    forecasts are saved as null. Supplying a predictor includes its forecasts.
    """
    started = time.perf_counter()
    work = {"response_forwards_attempted": 0, "response_forwards": 0,
            "head_chunks_attempted": 0, "head_chunks": 0, "blocks": 0}
    result = {"status": "running", "responses": [], "work": work}
    write_json(output, result)
    try:
        for binding in bindings:
            with preserve_readout_state(model):
                response = feedback[binding["response_index"]]
                if response.record_id != binding["record_id"]:
                    raise ValueError("Readout binding belongs to another feedback response.")
                observation = {"record_id": response.record_id, "anchors": binding["anchors"], "blocks": []}
                result["responses"].append(observation)
                if binding["anchors"]:
                    work["response_forwards_attempted"] += 1
                    blocks = model(response, anchors=torch.tensor([binding["anchors"]], dtype=torch.long))
                    work["response_forwards"] += 1
                    if blocks.anchors.cpu().tolist()[0] != binding["anchors"]:
                        raise ValueError("Draft forward changed the bound diagnostic anchors.")
                    for start in range(0, len(binding["anchors"]), chunk_blocks):
                        part = slice(start, start + chunk_blocks)
                        work["head_chunks_attempted"] += 1
                        logits = model.lm_head(blocks.hidden[:, part]).to(torch.bfloat16)
                        work["head_chunks"] += 1
                        if not bool(torch.isfinite(logits).all()):
                            raise ValueError("Predictor readout contains nonfinite native logits.")
                        labels = blocks.labels[:, part]
                        proposals = logits.argmax(-1)
                        valid, _, _, _, prefix = proposal_masks(
                            proposals, labels, blocks.weights[:, part], response.stop_token_ids,
                        )
                        margins = canonical_margins(logits, labels, valid)
                        if not bool(torch.isfinite(margins).all()):
                            raise ValueError("Predictor margins overflowed FP32 subtraction.")
                        prefix_lengths = prefix.sum(-1)
                        for (
                            anchor, canonical_tokens, valid_positions,
                            predicted_tokens, token_margins, prefix_length,
                        ) in zip(
                            binding["anchors"][part],
                            labels[0].cpu().tolist(),
                            valid[0].cpu().tolist(),
                            proposals[0].cpu().tolist(),
                            margins[0].cpu().tolist(),
                            prefix_lengths[0].cpu().tolist(),
                            strict=True,
                        ):
                            observation["blocks"].append({
                                "anchor": anchor, "labels": canonical_tokens, "valid": valid_positions,
                                "proposals": predicted_tokens, "margins": token_margins,
                                "prefix_length": prefix_length,
                            })
                            work["blocks"] += 1
                        del logits
                    del blocks
                if collect_features or predictor is not None:
                    observation["followers"] = forecast_followers(observation, predictor)
                write_json(output, result)
        result["status"] = "completed"
    finally:
        if result["status"] == "running":
            result["status"] = "failed"
        result["seconds"] = time.perf_counter() - started
        write_json(output, result)
    return result


def label_transition(before, after):
    """Join completed observations; a later token match alone is not a repair."""
    if before["status"] != "completed" or after["status"] != "completed":
        raise ValueError("Predictor labels require two completed readouts.")
    rows = []
    for parent, child in zip(before["responses"], after["responses"], strict=True):
        if (parent["record_id"], parent["anchors"]) != (child["record_id"], child["anchors"]):
            raise ValueError("Before/after responses or anchors do not match.")
        lengths = {}
        for old, new in zip(parent["blocks"], child["blocks"], strict=True):
            if any(old[key] != new[key] for key in ("anchor", "labels", "valid")):
                raise ValueError("Before/after blocks changed canonical tokens or supervision.")
            lengths[new["anchor"]] = new["prefix_length"]
        rows.extend({**forecast, "target": int(lengths[forecast["anchor"]] >= forecast["position"])}
                    for forecast in parent["followers"])
    return rows
