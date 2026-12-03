"""Detached COMMON_SCORE continuation evidence for the current draft blocks.

Ported from DFlash-Online's executed PR74 scorer at c6f86a65f59f103a7dfa948de6b6c59cbcca24af.
The predictor stays fixed during an event; fitting and history do not belong here.
"""

from typing import NamedTuple

import torch

from graduate.config.settings import PredictorSettings


class FrozenPredictor:
    """A fixed logistic predictor, with FP32 parameters cached once per device."""

    def __init__(self, parameters: PredictorSettings):
        # Configuration owns schema validation. Here we only check conversion:
        # finite Python values can overflow FP32, and tiny scales can become zero.
        self.mean = torch.tensor(parameters.mean, dtype=torch.float32)
        self.scale = torch.tensor(parameters.scale, dtype=torch.float32)
        self.coefficients = torch.tensor(parameters.coefficients, dtype=torch.float32)
        self.intercept = torch.tensor(parameters.intercept, dtype=torch.float32)
        values = torch.cat((self.mean, self.scale, self.coefficients, self.intercept.reshape(1)))
        if not bool(torch.isfinite(values).all()) or bool((self.scale <= 0).any()):
            raise ValueError("Predictor parameters must remain finite with positive scales in FP32.")
        self._device_parameters = {}

    @torch.no_grad()
    def __call__(self, features):
        features = features.detach().float()
        device = features.device
        if device not in self._device_parameters:
            self._device_parameters[device] = tuple(value.to(device) for value in (
                self.mean, self.scale, self.coefficients, self.intercept,
            ))
        mean, scale, coefficients, intercept = self._device_parameters[device]
        return torch.sigmoid(intercept + ((features - mean) / scale) @ coefficients)


class ContinuationFeatures(NamedTuple):
    features: torch.Tensor       # [..., slots, 12], in FEATURE_NAMES order
    old_scores: torch.Tensor     # [...], original consecutive-tail support
    high_eligible: torch.Tensor  # Correct followers after a HIGH block's next error
    low_eligible: torch.Tensor   # Every correct follower of a LOW first error


@torch.no_grad()
def continuation_features(margins, matches, valid, first_error) -> ContinuationFeatures:
    """Build the twelve qualified features without changing current predictions.

    Reuse ``matches`` and ``first_error`` from the objective's selection.
    ``valid`` already excludes the seed and stops at EOS or a sequence boundary.
    Correctness comes from native argmax; a zero margin alone does not resolve ties.
    """
    margins = margins.detach().float()
    block_size = margins.shape[-1]
    slots = torch.arange(block_size, device=margins.device)
    error_position = torch.where(first_error, slots, block_size).amin(-1)
    last_valid = torch.where(valid, slots, 0).amax(-1)
    followers = valid & (slots > error_position.unsqueeze(-1))
    later_errors = followers & ~matches
    next_error = torch.where(later_errors, slots, block_size).amin(-1)
    run_end = torch.minimum(next_error - 1, last_valid)
    run_length = (run_end - error_position).clamp_min(0)
    high = (error_position < block_size) & (run_length > 0)
    low = (error_position < block_size) & ~high

    # Keep the two executed tanh layouts: follower-only for original TAIL,
    # full block for predictor features. Sharing their outputs would change
    # the qualified numerical execution, rather than just removing metadata.
    tail_support = torch.zeros_like(margins)
    tail_support[followers] = torch.tanh(margins[followers] / 2).clamp_min(0)
    running_minimum = torch.where(followers, tail_support, 1.0).cummin(-1).values
    old_scores = (running_minimum * followers).sum(-1) / (block_size - 2)

    support = torch.tanh(margins / 2).clamp_min(0)
    # Incorrect followers increase the divisor but do not reset the minimum
    # over correct followers. A correctly predicted tie DOES reduce it to zero.
    minimum_support = torch.where(followers & matches, support, 1.0).cummin(-1).values
    later_error_count = later_errors.long().cumsum(-1)
    error_count = 1 + later_error_count
    deficit = (-margins).clamp_min(0)
    later_deficit = torch.where(later_errors, deficit, 0.0)
    later_mean_deficit = later_deficit.cumsum(-1) / later_error_count.clamp_min(1)
    later_max_deficit = later_deficit.cummax(-1).values
    prefix = valid & (slots < error_position.unsqueeze(-1))
    prefix_margin = torch.where(prefix, margins, torch.inf).amin(-1)
    prefix_margin = torch.where(prefix.any(-1), prefix_margin, 0.0)
    first_deficit = deficit.gather(
        -1, error_position.clamp_max(block_size - 1).unsqueeze(-1),
    ).squeeze(-1)

    def across_slots(value):
        return value.unsqueeze(-1).expand_as(margins)

    features = torch.stack((
        across_slots(error_position), across_slots(run_length),
        across_slots((last_valid - error_position).clamp_min(0)),
        slots - error_position.unsqueeze(-1), error_count, across_slots(old_scores), minimum_support,
        across_slots(torch.log1p(first_deficit)), across_slots(torch.log1p(prefix_margin)),
        across_slots(error_position == 1),
        torch.log1p(later_mean_deficit), torch.log1p(later_max_deficit),
    ), dim=-1).float()
    high_eligible = high.unsqueeze(-1) & followers & matches & (slots > run_end.unsqueeze(-1))
    low_eligible = low.unsqueeze(-1) & followers & matches
    return ContinuationFeatures(features, old_scores, high_eligible, low_eligible)


@torch.no_grad()
def canonical_margins(logits, labels, valid):
    """Native BF16 rival selection followed by FP32 subtraction."""
    selected = logits.detach()[valid]
    canonical = labels[valid].unsqueeze(-1)
    wrong = selected.clone()
    wrong.scatter_(-1, canonical, -torch.inf)
    rivals = wrong.argmax(-1, keepdim=True)
    margins = torch.zeros_like(labels, dtype=torch.float32)
    margins[valid] = (selected.gather(-1, canonical).squeeze(-1).float()
                      - selected.gather(-1, rivals).squeeze(-1).float())
    return margins


@torch.no_grad()
def continuation_scores(logits, labels, valid, first_error, predictor, *, matches):
    """Return one detached score per block and an on-device validity flag.

    Logits are the existing BF16 head output. No model forward or additional
    full-vocabulary proposal argmax is needed. Blocks remain the qualified size 16.
    """
    block_size = labels.shape[-1]
    margins = canonical_margins(logits, labels, valid)

    follower_capacity = block_size - 2
    evidence = continuation_features(margins, matches, valid, first_error)
    old_scores = evidence.old_scores
    # Feature 6 is minimum correct-follower support; feature 4 is the error count.
    shared_credit = evidence.features[..., 6] / evidence.features[..., 4]
    discounts = torch.zeros_like(margins)
    # Preserve the executed predictor batch shapes and HIGH-then-LOW addition.
    discounts[evidence.high_eligible] = predictor(evidence.features[evidence.high_eligible])
    high_credit = torch.where(evidence.high_eligible, shared_credit, 0.0)
    scores = old_scores + (high_credit * discounts).sum(-1) / follower_capacity
    shared_scores = old_scores + high_credit.sum(-1) / follower_capacity
    discounts[evidence.low_eligible] = predictor(evidence.features[evidence.low_eligible])
    low_credit = torch.where(evidence.low_eligible, shared_credit, 0.0)
    scores = scores + (low_credit * discounts).sum(-1) / follower_capacity
    shared_scores = shared_scores + low_credit.sum(-1) / follower_capacity

    valid_scores = (torch.isfinite(margins[valid]).all() & torch.isfinite(scores).all()
                    & (scores >= old_scores).all() & (scores <= shared_scores).all()
                    & (shared_scores <= 1).all())
    return scores, valid_scores
