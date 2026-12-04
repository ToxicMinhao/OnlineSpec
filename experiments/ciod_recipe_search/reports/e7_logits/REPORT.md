# CIOD E7 native output disagreement

## Material Passport

ARS experiment-agent execution and independent CPU audit, 2026-12-04 UTC.
Scope: two retained E4/E7 native replays, followed by a repaired recording retry;
four total diagnostic generations, zero training/Adam, zero new feedback.
The production campaign and Graduate algorithm remain unchanged.

## Finding

The immediate cause is confirmed: a small change in the native target's score
breaks an exact maximum tie. The draft's rejected token was not incorrectly
accepted. Both completed instrumented replays reproduce their own original output,
termination, complete verification trace, raw block observations, prefill count
and graph flags exactly.

At absolute target input position 1450 (predicting output token 783), both runs
have the same 16 candidate IDs, positions 1450–1465 and logically identical
committed prefix. The target's existing logits, captured before verification
adjustments, are:

| Native trajectory | Token 311: ` to` | Token 369: ` for` | Maximum set | Native choice |
|---|---:|---:|---|---|
| E4 reference | 27.125 | 27.125 | 311, 369 | 311 (` to`) |
| A0 E7 | 27.000 | 27.125 | 369 | 369 (` for`) |

The ` to` score decreases by 0.125. E4's native argmax selects the first maximum,
311. E7 has a unique winner, 369. These are represented scores from the qualified
BF16 target path; SGLang exposes the saved logit vectors as FP32. No extra forward,
softmax, forced token, alternate precision, altered sampling or target-only run
was used to obtain them. The 0.125 is a logit difference, not a probability or
percentage.

Both responses have 792 tokens and end at EOS 151645. Their first 783 tokens are
identical. Only output indices 783–785 differ: `to handle different` becomes
`for different input` in the closing sentence. The generated code portion is
identical; no execution-based code-quality test is claimed. Similar meaning does
not satisfy the current exact-token gate.

At the disputed block E7 correctly rejects proposed token 311, accepts zero draft
proposals, and emits target token 369. E4 accepts one proposal and advances two
tokens. All retained 153 E4 and 146 E7 verification blocks and all replayed blocks
are checked against the consecutive-match/commit rule. Different numbers of
calls are expected for different drafts; these diagnostic timings are not a
latency comparison because observing scores adds synchronization and I/O.

## What is established, and what remains unproved

This is confirmed target-score/argmax sensitivity across the two native
speculative trajectories. It is not evidence of an exploding training update,
insufficient RAM, a malformed prompt, output slicing, EOS handling, or an
unchecked draft acceptance. No equality-restoring production code fix has been
identified.

Earlier verification partitions differ even though their emitted tokens match.
Small differences in the numerical target-cache/attention history are therefore
plausible. This diagnosis does not identify the particular upstream operation
that produced the changed score, compare internal KV tensors, or prove the
absence of every lower-level runtime defect. The current disputed block itself
has identical width, inputs and positions; attributing it to a changed current
block size would be incorrect.

A separate source review found no demonstrated logical commit/indexing defect in
SGLang's greedy acceptance, synchronous length update, FA3 page-table preparation
or draft KV append paths. Cached rows contain the old seed plus accepted drafts;
the newly emitted bonus becomes the next uncached seed. Rejected slots are kept
outside the next logical prefix and overwritten as the next block is written.
The six inspected SGLang 0.5.18 files match byte-for-byte between Fenrir and A800;
see `UPSTREAM_SOURCE_AUDIT.json`. Source review is not a KV-value oracle.

## Diagnostic recording bug and retained retry

Attempt 001 at `f0f5267f044fcdddb89c2c7e147b3c054932b177` reproduced both native
trajectories exactly but saved no vocabulary vectors. The newly added observer
used `is_extend()` to exclude prefill; SGLang 0.5.18 also returns true for
TARGET_VERIFY. Thus the diagnostic skipped the very verification forwards it
needed. This recording bug did not exist in production and did not cause E7's
original mismatch. Its `not_reproduced` receipt label includes the failed logit
binding; all six native output/trace comparisons in that receipt are true.

The narrow repair positively selects `is_target_verify()`. A new regression test
executes the installed native enum definition rather than relying on the earlier
inaccurate fake mode. All 31 focused CPU checks pass on both hosts. Independent
source review covers the hook, process cleanup, phase coordination and repair.

Attempt 002 at `a66286247ad03818ae8235d30165188f9178e43c` retains the full vectors,
including hypothetical rejected-history occurrences at position 1450. The final
comparison selects exactly one row per arm by the original complete 16-token
input, positions and row zero, not merely the first occurrence of that position.
The two original checkpoint files are unchanged according to before/after SHA256
checks performed on A800. No checkpoint tensor was transferred to Fenrir.

The standing user-authorized repair/retry policy was applied; the failed recording
attempt, its source and every generation/startup cost remain separate. The
original campaign clock is unchanged. The live production checkout was not edited.

## Audit and work accounting

The independent audit passes **4,455 checks with zero failures** for attempt 002.
Attempt 001 deliberately remains failed for missing observation: its audit has
nine failed recording/binding checks while all six native trajectory comparisons
pass for each arm. See `AUDIT_ATTEMPT_001.json` and `AUDIT_ATTEMPT_002.json`.
The independent auditor imports no production comparison helpers. Its five
fixture/negative-control tests pass. Both quiet intervals pass the recorded
phase-ownership audit (`PHASE_AUDIT.json`).

All seven saved vectors (three E4, four E7 occurrences) are finite. At the selected
committed row, 131,192 of 151,936 vocabulary coordinates differ, with maximum
absolute difference 0.125 and L2 difference 11.7407638064. These dense small
numerical changes should not be misdescribed as a single changed tensor element;
the two leading scores above explain the actual discrete token choice.

| Attempt / arm | Native trajectory reproduced | Scores captured | Loading (s) | Generation API (s) | Worker elapsed (s) |
|---|---|---|---:|---:|---:|
| 001 / E4 | Yes | No | 31.887 | 2.498 | 34.930 |
| 001 / E7 | Yes | No | 32.069 | 2.372 | 34.984 |
| 002 / E4 | Yes | Yes | 32.025 | 2.661 | 35.209 |
| 002 / E7 | Yes | Yes | 31.263 | 2.541 | 34.325 |

Across both attempts: **four completed generations, zero optimizer steps**;
139.449 diagnostic worker-seconds, including
127.244s loading and
10.071s generation API time. Peak Torch
allocated memory is 20,343,804,416 bytes (20.344 GB), not total
physical GPU use. Queue waits were 235.366s and 979.750s; exclusive diagnostic
intervals were about 82.910s and 82.386s, including CPU hashing and orchestration.

Per attempt, request runner calls are E4 target154/draft153 and E7
target147/draft146. Each fresh engine also observes 150 target prefill-body
startup calls, three target decode-capture callbacks and three draft
decode-capture callbacks; startup ModelRunner.forward counts are zero. Across
four engines, the separate startup counters total 600/12/12 respectively.
Counter scopes and all attempted/completed counts are retained in `COSTS.json`;
API/body observations are not blindly added as physical-forward totals.


Both attempts used physical GPU0, UUID
`GPU-9986735a-3e68-d1bd-5998-9634ef24341e`, under the existing exclusive phase
coordinator. Campaign training reached normal boundaries before the diagnostic;
no training process was suspended. Parked parent CUDA contexts were recorded and
allowed, while active uncoordinated GPU processes were rejected. Loading, normal
startup, generation, cleanup, CPU hashing and queue waits are separately retained.
The logit-copy overhead makes these costs unsuitable as benchmark timings.

No files were deleted. A800 still had approximately 1,014.95 GB free after the
repaired attempt, above the 400 GB reserve. Fenrir had approximately 27 GiB free;
only compact diagnostic evidence is retrieved, with no training migration.

## Campaign consequence and prevention

A0 completed E7 training and stopped on its nineteenth probe request: 18 valid,
1 invalid, 45 unattempted. While this diagnosis was being prepared, A2 completed
E9 training and stopped on the same request with exactly the same three-token
change and the same 18/1/45 accounting. A2 is retained evidence only; it was not
replayed in this diagnostic. During final evidence retrieval, A5 likewise
completed E8 training and stopped on this same request, with the same three-token
change, 792-token EOS output and 18/1/45 accounting. See
`A5_LATEST_FAILURE.json`. No extra A2/A5 replay was run. Independent valid trials
continue.

The failing checkpoints and all original evidence remain available. None of A0, A2 or A5 has been silently validated or restarted. The current shared canonical
output requirement remains in effect.

The reusable passive observer and installed-enum regression test prevent this
specific recording failure and make future target-choice disagreements diagnosable.
They do not prevent the observed trajectory-dependent target-score differences. Changing
precision, forcing the canonical token, changing tie handling, or accepting
non-identical outputs would change either serving behavior or the comparison
contract; none was done. If the campaign is to resume these arms, the next decision
is how to handle demonstrated numerical output differences under the shared
reference policy. This result does not justify ignoring arbitrary mismatches.

## Evidence locations

Implementation/repair: `experiments/ciod_recipe_search/e7_{diagnostic,capture}.py`,
`E7_DIAGNOSTIC_PLAN.md`, `E7_DIAGNOSTIC_REPAIR.md`, and focused tests in this PR.

A800 diagnostic root:
`/data/sources/minhao/Graduate-data/ciod_recipe_search_20261203/diagnostics/`.
Both `e7_logits_attempt001` and `e7_logits_attempt002` retain manifests, raw engine
outputs, complete traces, receipts, logs and native work counters; the repaired
attempt also retains every captured full vocabulary vector.

Fenrir compact evidence and CPU audit:
`/home/minhao2/EAGLE_SPEC/research/ciod_recipe_search_20261203/e7_native_diagnostic_20261204/`.
Original retained-evidence review:
`research/ciod_recipe_search_20261203/e7_output_diagnostic_20261204/REPORT.md`.
