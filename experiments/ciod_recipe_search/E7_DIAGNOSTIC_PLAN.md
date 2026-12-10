# E7 native target-choice diagnosis

## Material Passport

ARS experiment-agent run mode; user-authorized bounded diagnosis on A800,
2026-12-04. This is engineering evidence, not an additional recipe trial.

Replay the retained nineteenth probe request once with E4 and once with A0 E7,
using the original exports and Graduate/SGLang 0.5.18 configuration. Use the exact
saved prompt IDs, native greedy generation and capture=False. No training,
optimizer, feedback preparation, synthetic forced tokens, extra generation
warmups or precision changes. Each engine performs its normal initialization.

Record all target logits at absolute input position 1450 without changing the
returned native tensor. Keep every occurrence, including hypothetical rejected
histories; select the committed discrepancy row using the saved full block and
trace. Require each replay to reproduce its own retained tokens, EOS, complete
trace, raw blocks and graph flags before interpreting the pair as reproduction.
Save raw evidence before checking agreement. A failed reproduction remains visible.

Budget: exactly two complete-request attempts, zero Adam applications, zero new
feedback responses. Count initialization graph captures, request target/draft
forwards and their costs separately. At most 100 MB additional result writes,
plus the small isolated source checkout; preserve 400 GB free disk. The diagnostic
is not a serving-speed benchmark because copying logits introduces synchronization.

Use the campaign's existing exclusive phase lease across both cards. Start on
physical GPU0 at the next natural quiet boundary; do not suspend training or edit
its live checkout. Each replay owns a separate subprocess and fresh engine; release
ownership only after its process group and GPU allocations have gone. Native
replay timeout: 30 minutes per child; phase-wait timeout: one hour. Record all work
against the unchanged campaign clock. Preserve the original A0 failure and leave
its exact canonical-output gate intact.

Compare token311 (` to`) and token369 (` for`) scores and full-vector differences.
A reproduced near-tie/argmax change confirms the immediate numerical cause; it
alone does not identify which upstream attention/cache operation produced it.
A verified implementation defect may be repaired without changing the algorithm.
If no such defect is demonstrated, do not invent a fix or silently waive the gate.
