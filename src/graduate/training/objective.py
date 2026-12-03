"""C + K+ + PAIR with optional TAIL or COMMON_SCORE ADAPT continuation credit.

Native forward KL stays BF16. PAIR, detached allocation and response sums use
FP32. Only correct prefixes and their first errors receive direct loss.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from graduate.config.settings import ObjectiveSettings
from graduate.training.continuation import continuation_scores


@torch.no_grad()
def proposal_masks(proposals, labels, weights, stop_token_ids):
    """Share native validity and first-error selection with predictor readouts."""
    matches = proposals == labels
    terminal = torch.zeros_like(labels, dtype=torch.bool)
    for token_id in stop_token_ids:
        terminal |= labels == token_id
    terminal_indicators = terminal.long()
    after_terminal = terminal_indicators.cumsum(-1) - terminal_indicators > 0
    available = (weights > 0) & ~after_terminal
    valid = torch.zeros_like(available)
    valid[..., 1:] = available[..., 1:].long().cumprod(-1).bool()
    errors = valid & ~matches
    error_indicators = errors.long()
    earlier_errors = error_indicators.cumsum(-1) - error_indicators
    selected = valid & (earlier_errors == 0)
    return valid, matches, selected, selected & errors, selected & matches


class ResponseTerms(NamedTuple):
    """Pool chunk scalars before redistribution; successor groups hold first errors.

    An absent or incorrect next proposal counts as an unmatched successor.
    """

    native_numerator: torch.Tensor
    selected_weight: torch.Tensor
    unmatched_successor_weight: torch.Tensor
    matched_successor_weight: torch.Tensor
    unmatched_successor_numerator: torch.Tensor
    matched_successor_numerator: torch.Tensor
    prefix_delta: torch.Tensor
    changed_prefix_positions: torch.Tensor
    unmatched_pair_numerator: torch.Tensor
    matched_pair_numerator: torch.Tensor
    matched_score_weight: torch.Tensor
    matched_score_kl: torch.Tensor
    matched_score_pair: torch.Tensor
    unmatched_score_weight: torch.Tensor
    unmatched_score_kl: torch.Tensor
    unmatched_score_pair: torch.Tensor
    pair_roundoff_clamps: torch.Tensor
    repair_count: torch.Tensor
    validity: torch.Tensor  # Detached PAIR/TAIL checks; inspected once per response.
    high_scores: torch.Tensor

    def __add__(self, other):
        # Loss scalars keep their original addition order. Validity uses AND;
        # one invalid chunk must invalidate the complete response.
        # Keep one score per HIGH repair to detect exact response-wide no-ops.
        return ResponseTerms(
            *(left + right for left, right in zip(self[:-2], other[:-2])),
            self.validity & other.validity,
            torch.cat((self.high_scores, other.high_scores)),
        )


@torch.no_grad()
def _prefix_weights(probability, weights, valid, prefix, settings):
    """Move at most 25% of each prefix weight while preserving its block's mass."""
    smoothing = settings.prefix_probability_smoothing
    factors = torch.where(valid, smoothing + (1 - smoothing) * probability, 1.0)
    products = factors.cumprod(-1) * valid
    # Score every valid proposal, including the tail after the first error.
    # Only the correct prefix receives redistributed weight.
    scores = products.flip(-1).cumsum(-1).flip(-1)

    prefix_mass = (weights * prefix).sum(-1, keepdim=True)
    score_mass = (scores * prefix).sum(-1, keepdim=True)
    desired_weights = prefix_mass * scores / torch.where(score_mass > 0, score_mass, 1.0)
    relative_change = torch.where(
        prefix, desired_weights / torch.where(prefix, weights, 1.0) - 1, 0.0,
    )
    max_change = relative_change.abs().amax(-1, keepdim=True)
    safe_max_change = torch.where(max_change > 0, max_change, 1.0)
    bounded_scale = torch.where(
        max_change > 0,
        (settings.prefix_relative_cap / safe_max_change).clamp(max=1),
        0.0,
    )
    allocated_weights = weights * (1 + bounded_scale * relative_change)
    movable = prefix & (prefix.sum(-1, keepdim=True) > 1)
    return torch.where(movable, allocated_weights, weights)


def _repair_pair_loss(draft_logits, teacher_logits, labels, proposals, first_error):
    """PAIR: (1 - target pair mass) * conditional KL, one row per first error."""
    pair_ids = torch.stack((labels[first_error], proposals[first_error]), dim=-1)
    # Select before promoting: no full-block FP32 vocabulary tensor is needed.
    draft_pair = draft_logits[first_error].gather(-1, pair_ids).float()
    with torch.no_grad():
        teacher_rows = teacher_logits[first_error].float()
        selected_finite = torch.isfinite(draft_pair).all() & torch.isfinite(teacher_rows).all()
        teacher_pair = teacher_rows.gather(-1, pair_ids)
        teacher_log_probability = F.log_softmax(teacher_pair, dim=-1)
        pair_partition = torch.logsumexp(teacher_pair, dim=-1)
        full_partition = torch.logsumexp(teacher_rows, dim=-1)
        log_pair_mass = pair_partition - full_partition
        tolerance = 8 * torch.finfo(torch.float32).eps * torch.maximum(
            torch.ones_like(full_partition),
            torch.maximum(pair_partition.abs(), full_partition.abs()),
        )
        # This scientific boundary cannot be left to Python: a bad mass can
        # otherwise become a finite, negative loss. Permit only FP32 roundoff.
        mass_valid = torch.isfinite(log_pair_mass).all() & ~(log_pair_mass > tolerance).any()
        roundoff_clamps = (log_pair_mass > 0).sum().float()
        complement = -torch.expm1(log_pair_mass.clamp_max(0))
    draft_log_probability = F.log_softmax(draft_pair, dim=-1)
    pair_kl = (teacher_log_probability.exp()
               * (teacher_log_probability - draft_log_probability)).sum(-1)
    extra_loss = complement * pair_kl
    # Keep the original expression so checkpoint recomputation saves the same
    # tensors; the resulting Boolean flag itself has no gradient.
    validity = torch.stack((selected_finite, mass_valid, torch.isfinite(extra_loss).all()))
    return extra_loss, roundoff_clamps, validity


@torch.no_grad()
def _continuation_scores(logits, labels, valid, first_error):
    """TAIL: normalize follower support by the block's maximum follower count."""
    block_size = labels.shape[-1]
    slots = torch.arange(block_size, device=labels.device)
    error_position = torch.where(first_error, slots, block_size).amin(-1)
    followers = valid & (slots > error_position.unsqueeze(-1))
    follower_logits = logits[followers]
    canonical_ids = labels[followers].unsqueeze(-1)
    canonical_logits = follower_logits.gather(-1, canonical_ids).squeeze(-1).float()
    # Modify only the detached selected copy, never the native prediction logits.
    follower_logits.scatter_(-1, canonical_ids, -torch.inf)
    rival_logits = follower_logits.max(-1).values.float()
    margins = canonical_logits - rival_logits
    margins_finite = torch.isfinite(margins).all()
    support = torch.zeros_like(labels, dtype=torch.float32)
    support[followers] = torch.tanh(margins / 2).clamp_min(0)
    running_minimum = torch.where(followers, support, 1.0).cummin(-1).values
    follower_capacity = block_size - 2  # Exclude the seed and earliest first error.
    return (running_minimum * followers).sum(-1) / follower_capacity, margins_finite


def compute_chunk(draft_logits, teacher_logits, labels, weights, stop_token_ids,
                  settings: ObjectiveSettings, predictor=None) -> ResponseTerms:
    """Consume [1, blocks, slots, vocabulary] logits and [1, blocks, slots] labels.

    Slot zero is the known seed. Weights already include response bounds and
    the native position decay. Nothing here samples anchors or shifts labels.
    """
    if settings.continuation == "adapt" and predictor is None:
        raise ValueError("ADAPT loss requires an active predictor; use continuation='none' before fitting.")
    draft_logits = draft_logits.to(torch.bfloat16)
    teacher_logits = teacher_logits.detach().to(torch.bfloat16)
    teacher_probability = F.softmax(teacher_logits, dim=-1)
    log_probability = F.log_softmax(draft_logits, dim=-1)
    token_loss = F.kl_div(log_probability, teacher_probability, reduction="none").sum(-1)

    with torch.no_grad():
        # These coefficients also appear outside no_grad in the loss reduction.
        base_weights = weights.detach().float()
        proposals = draft_logits.argmax(-1)
        valid, matches, selected, first_error, prefix = proposal_masks(
            proposals, labels, base_weights, stop_token_ids,
        )
        selected_weights = base_weights * selected

        # K+ prioritizes first errors followed by a valid, already-correct token.
        # A missing or incorrect successor belongs to the other group.
        successor_matches = torch.zeros_like(valid)
        successor_matches[..., :-1] = valid[..., 1:] & matches[..., 1:]
        unmatched_successor_weights = base_weights * (first_error & ~successor_matches)
        matched_successor_weights = base_weights * (first_error & successor_matches)

        canonical_log_probability = log_probability.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        # Exponentiate AFTER converting the native BF16 log-probability to FP32.
        canonical_probability = canonical_log_probability.float().exp()
        allocated_weights = _prefix_weights(canonical_probability, base_weights, valid, prefix, settings)
        changed_positions = ((allocated_weights != base_weights) & prefix).sum().float()

        if settings.continuation == "adapt":
            scores, continuation_valid = continuation_scores(
                draft_logits, labels, valid, first_error, predictor, matches=matches,
            )
        elif settings.continuation == "none":
            scores = torch.zeros_like(base_weights[..., 0])
            continuation_valid = torch.ones((), dtype=torch.bool, device=labels.device)
        else:
            scores, continuation_valid = _continuation_scores(draft_logits, labels, valid, first_error)
        repair_scores = scores.unsqueeze(-1).expand_as(weights)[first_error]
        repair_weights = base_weights[first_error]
        high_repairs = successor_matches[first_error]
        high_weighted_scores = repair_weights * high_repairs * repair_scores
        low_weighted_scores = repair_weights * ~high_repairs * repair_scores

    pair_loss, roundoff_clamps, pair_validity = _repair_pair_loss(
        draft_logits, teacher_logits, labels, proposals, first_error,
    )
    weighted_pair_loss = repair_weights * pair_loss
    return ResponseTerms(
        native_numerator=(token_loss * selected_weights).sum(),
        selected_weight=selected_weights.sum(),
        unmatched_successor_weight=unmatched_successor_weights.sum(),
        matched_successor_weight=matched_successor_weights.sum(),
        unmatched_successor_numerator=(token_loss * unmatched_successor_weights).sum(),
        matched_successor_numerator=(token_loss * matched_successor_weights).sum(),
        prefix_delta=((allocated_weights - base_weights) * token_loss).sum(),
        changed_prefix_positions=changed_positions,
        unmatched_pair_numerator=weighted_pair_loss[~high_repairs].sum(),
        matched_pair_numerator=weighted_pair_loss[high_repairs].sum(),
        matched_score_weight=high_weighted_scores.sum(),
        # Keep separate BF16 KL gathers for HIGH/LOW backward branches; sharing
        # their intermediate can change gradient accumulation rounding.
        matched_score_kl=(high_weighted_scores * token_loss[first_error]).sum(),
        matched_score_pair=(high_weighted_scores * pair_loss).sum(),
        unmatched_score_weight=low_weighted_scores.sum(),
        unmatched_score_kl=(low_weighted_scores * token_loss[first_error]).sum(),
        unmatched_score_pair=(low_weighted_scores * pair_loss).sum(),
        pair_roundoff_clamps=roundoff_clamps,
        repair_count=first_error.sum().float(),
        validity=torch.cat((continuation_valid.reshape(1), pair_validity)),
        high_scores=repair_scores[high_repairs],
    )


def reduce_response(terms: ResponseTerms, settings: ObjectiveSettings):
    """Build the native loss, replace repair allocation, then normalize once."""
    # Keep checks on-device across chunks (and checkpoint recomputation). One
    # small transfer rejects invalid data before backward or an optimizer step.
    errors = (
        ("ADAPT received nonfinite margins or out-of-bounds continuation scores"
         if settings.continuation == "adapt" else "TAIL received nonfinite continuation margins"),
        "PAIR received nonfinite selected logits",
        "PAIR target mass is nonfinite or exceeds one beyond FP32 roundoff",
        "PAIR produced nonfinite loss",
    )
    for valid, message in zip(terms.validity.tolist(), errors):
        if not valid:
            raise ValueError(message)

    numerator = terms.native_numerator
    unmatched_weight = terms.unmatched_successor_weight
    matched_weight = terms.matched_successor_weight
    unmatched_multiplier = unmatched_weight.new_ones(())
    matched_multiplier = matched_weight.new_ones(())
    if bool((unmatched_weight > 0) & (matched_weight > 0)):
        priority_weight = unmatched_weight + 2 * matched_weight
        redistribution = settings.first_error_redistribution_fraction
        unmatched_multiplier = 1 - redistribution * matched_weight / priority_weight
        matched_multiplier = 1 + redistribution * unmatched_weight / priority_weight
        numerator = numerator + redistribution * (
            unmatched_weight * terms.matched_successor_numerator
            - matched_weight * terms.unmatched_successor_numerator
        ) / priority_weight
    kplus_numerator = numerator
    # Branch on coefficient movement, never the delta's value: a zero-valued
    # correction may still have a nonzero derivative. Neutral graphs stay exact.
    if bool(terms.changed_prefix_positions > 0):
        numerator = numerator + terms.prefix_delta

    pair_numerator = (unmatched_multiplier * terms.unmatched_pair_numerator
                      + matched_multiplier * terms.matched_pair_numerator)
    # With no repair there is no PAIR graph to add. A zero-valued loss WITH
    # repairs still follows the original path; do not branch on the loss value.
    if bool(terms.repair_count > 0):
        numerator = numerator + pair_numerator

    tail_delta = matched_weight.new_zeros(())
    common_delta = matched_weight.new_zeros(())
    repair_budget = unmatched_weight + matched_weight
    common_active = settings.continuation == "adapt" and bool(repair_budget > 0)
    tail_active = (settings.continuation == "tail"
                   and bool(unmatched_weight > 0) and terms.high_scores.numel() > 1
                   and not bool((terms.high_scores == terms.high_scores[0]).all()))
    if common_active:
        weighted_score = terms.matched_score_weight + terms.unmatched_score_weight
        scale = 0.5 * repair_budget / (repair_budget + weighted_score)
        common_base = 0.5 + scale
        # Replace native LOW/HIGH coefficients by beta * (common_base + scale*u).
        # Keep the executed factorization: regrouping BF16 loss paths changes
        # backward rounding. C and the original denominator are unchanged.
        common_delta = (
            (common_base - unmatched_multiplier)
            * (terms.unmatched_successor_numerator + terms.unmatched_pair_numerator)
            + (common_base - matched_multiplier)
            * (terms.matched_successor_numerator + terms.matched_pair_numerator)
            + scale * (
                (terms.unmatched_score_kl + terms.unmatched_score_pair)
                + (terms.matched_score_kl + terms.matched_score_pair)
            )
        )
        # Even equal/zero scores replace the old mixed-pool binary HIGH bonus.
        # A zero-valued delta can still carry a nonzero derivative.
        numerator = numerator + common_delta
    elif tail_active:
        fraction = matched_weight / (unmatched_weight + matched_weight)
        native_high_increase = 0.5 * (1 - fraction) / (1 + fraction)
        kappa = torch.minimum(native_high_increase, 0.5 - native_high_increase)
        mean_score = terms.matched_score_weight / matched_weight
        # Keep the frozen factorization, including both FKL and PAIR. Folding
        # coefficients into token losses would change native BF16 backward sums.
        tail_delta = kappa * (
            (terms.matched_score_kl + terms.matched_score_pair)
            - mean_score * (terms.matched_successor_numerator + terms.matched_pair_numerator)
        )
        numerator = numerator + tail_delta
    denominator = terms.selected_weight + settings.denominator_epsilon
    loss = numerator / denominator
    metrics = {
        "native_numerator": terms.native_numerator.detach(),
        "kplus_numerator": kplus_numerator.detach(),
        "prefix_delta": terms.prefix_delta.detach(),
        "numerator": numerator.detach(),
        "denominator": denominator.detach(),
        # Preserve the established log names: priorities are 1 and 2 respectively.
        "priority1_weight": unmatched_weight.detach(),
        "priority2_weight": matched_weight.detach(),
        "changed_prefix_positions": terms.changed_prefix_positions.detach(),
        "pair_numerator": pair_numerator.detach(),
        "pair_roundoff_clamps": terms.pair_roundoff_clamps.detach(),
        "repair_positions": terms.repair_count.detach(),
        "tail_delta": tail_delta.detach(),
        "tail_active": matched_weight.new_tensor(float(tail_active)),
        "common_delta": common_delta.detach(),
        "common_applied": matched_weight.new_tensor(float(common_active)),
    }
    return loss, metrics


def response_loss(draft_hidden, teacher_hidden, labels, weights, lm_head,
                  stop_token_ids, settings: ObjectiveSettings, chunk_blocks: int, predictor=None):
    """Project [1, blocks, slots, hidden] tensors in bounded checkpointed chunks."""
    def project_chunk(hidden, target_hidden, target_ids, position_weights):
        # compute_chunk owns the BF16 loss boundary; the native head is frozen.
        draft_logits = lm_head(hidden)
        with torch.no_grad():
            teacher_logits = lm_head(target_hidden)
        return compute_chunk(draft_logits, teacher_logits, target_ids, position_weights,
                             stop_token_ids, settings, predictor)

    totals = None
    for start in range(0, draft_hidden.shape[1], chunk_blocks):
        stop = start + chunk_blocks
        chunk = (draft_hidden[:, start:stop], teacher_hidden[:, start:stop],
                 labels[:, start:stop], weights[:, start:stop])
        if torch.is_grad_enabled() and draft_hidden.requires_grad:
            terms = checkpoint(project_chunk, *chunk, use_reentrant=False)
        else:
            terms = project_chunk(*chunk)
        totals = terms if totals is None else totals + terms
    return reduce_response(totals, settings)
