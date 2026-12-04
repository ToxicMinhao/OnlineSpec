# Passive observer repair — preserve attempt 001

Attempt 001 ran both authorized native generations at f0f5267. Each replay exactly
reproduced its retained tokens, EOS, full trace, raw blocks, prefill count and
CUDA-graph flags. Both checkpoint files remained unchanged. The logit diagnostic
was incomplete: it saved no vectors. The receipt label `not_reproduced` includes
that missing diagnostic binding; it does not mean the generated output differed.

The new observer used `ForwardMode.is_extend()` to exclude prefill. In pinned
SGLang 0.5.18 that predicate also includes TARGET_VERIFY. Thus it inadvertently
excluded every target verification forward. This is a diagnostic-instrumentation
bug, not the cause of the original E7 output discrepancy. The narrow repair admits
`is_target_verify()` explicitly, with regression coverage reflecting the real
native enum contract. No serving/model/training code or setting changes.

The standing user-authorized repair/retry policy permits repeating the smallest
work needed after diagnosis and passing checks. Attempt 002 repeats the same two
requests with repaired recording, retains attempt 001 and its source, and records
four cumulative diagnostic generations, zero Adam steps, zero new feedback and
normal startup work for four fresh engines. No original failure is relabeled as
a successful logit capture. Retain the original campaign clock and quiet leases.
