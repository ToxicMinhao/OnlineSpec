# CIOD cross-GPU evaluation interference check

Authorized December 4, 2026, after CIOD Stage A completed. This is one bounded
engineering comparison, with no training, feedback collection, optimizer,
checkpoint change or scientific recipe search. Graduate and the completed CIOD
implementation remain unchanged.

GPU0 evaluates retained A0 E12 and A3 E12 using the existing 64-request CIOD
development probe, in its original order. GPU1 is either completely idle or runs
the same native evaluation workload with A0 E12, cycling through those requests.
All model/runtime, BF16, greedy, block-16, 2,048-token/EOS, context-4,096,
concurrency-one, cache and CUDA graph settings are inherited from CIOD. Capture
is disabled. Each engine gets the same two fixed warmup requests; initialization,
warmup, shutdown and synchronization costs are separate from scored timings.

| Round | First | Second | Third | Fourth |
|---|---|---|---|---|
| 1 | A0 idle | A3 busy | A0 busy | A3 idle |
| 2 | A0 busy | A3 idle | A0 idle | A3 busy |
| 3 | A0 idle | A3 busy | A0 busy | A3 idle |
| 4 | A0 busy | A3 idle | A0 idle | A3 busy |

This is 1,024 scored GPU0 completions, 32 foreground warmups, 16 background
warmups, and at most 1,024 background workload completions. Background work stops
at its next request boundary after GPU0 completes the block; actual work is
counted. There are zero Adam steps and zero new model checkpoints. Five GB of
additional disk allowance preserves the existing 400 GB reserve. Execution has
a two-hour watchdog; expected GPU execution is 30–40 minutes, plus review and
analysis. A failed attempt is retained rather than reset or silently repeated.

Both engines finish startup/warmup before a busy measurement. GPU1 starts native
evaluation before GPU0 is released and must keep evaluating through the last
foreground request. A cap exhausted early is a coverage failure. Monotonic API
intervals, outer request intervals, background counts and GPU telemetry establish
actual overlap. Normal evaluation gaps are recorded; 100% API-overlap is not
required. Both cards must be free of unrelated compute work. Initialization and
artifact transfers do not overlap foreground scoring.

Each output is saved before validation. Native decoding checks remain active;
tokens, termination, verification calls and accepted-token counts must match
that checkpoint's own retained CIOD final-repeat records. Cross-checkpoint
differences are reported, not forced equal. Exact inputs/checkpoint file hashes
are bound before generation and checked after execution. No slow requests,
unfavorable blocks or output variants are silently removed.

Primary effects are busy/idle ratios of summed native request times, separately
for A0 and A3. Complete outer-request times are reported separately. All four
within-round contrasts are retained. The ratio of total busy to total idle time
is the point estimate. A model-based 95% t interval on the four paired log block
ratios describes run-level uncertainty; with only four rounds its independence
and Gaussian assumptions are poorly testable. A request-only bootstrap is not
used to pretend that shared timing noise supplies 256 independent replications.

The key relative-performance contrast is
`log(A3_busy/A0_busy) - log(A3_idle/A0_idle)` within each round. Report its four
values and interval, alongside each condition's A3/A0 ratio. A ±0.5% change in
that ratio is a prespecified practical discussion margin because CIOD's observed
lead was approximately 1%. An interval wider than that margin leaves interference
unresolved; lack of a significant difference does not establish equivalence.
This guides a recommendation only, not automatic adoption of a scheduling policy.

Raw timings are never corrected by subtracting an assumed contention percentage.
The test applies to these fixed checkpoints, inputs, hardware orientation and
concurrent native-evaluation workload. It does not qualify overlapping training,
other models, GPU1 foreground timing, or universal latency calibration. The new
idle measurements are the controls; historical CIOD latencies are context only.
