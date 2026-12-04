# CIOD Stage A recipe search

Execution commit: `d0c39e45a2ef50cbc55ae26a07c5a3340e62edb8`. This screen varies only learning rate and passes after one shared E4 parent. It does not establish a globally optimal recipe or a full-horizon benefit.

The fastest best-measured point is A3_E12. Its observed latency reduction versus A0's best measured point is +0.980% (paired 95% interval [+0.263, +1.655]%).

## Matched E12 endpoints

All endpoints have equal eligible-feedback exposure, but different optimizer-update counts. Baseline: `A0_E12`.

| Recipe | Checkpoint | LR | Passes | Native seconds | Latency reduction vs A0 | Paired 95% interval | Calls |
|---|---|---:|---:|---:|---:|---:|---:|
| A3 | A3_E12 | 0.00015 | 2 | 238.030 | +0.980% | [+0.263, +1.655]% | 14999 |
| A5 | A5_E12 | 0.00015 | 4 | 238.888 | +0.623% | [-0.030, +1.223]% | 15031 |
| A0 | A0_E12 | 0.0003 | 2 | 240.386 | +0.000% | [+0.000, +0.000]% | 15118 |
| A2 | A2_E12 | 0.0003 | 4 | 241.422 | -0.431% | [-1.099, +0.222]% | 15187 |
| A1 | A1_E12 | 0.0003 | 1 | 241.893 | -0.627% | [-1.341, +0.051]% | 15219 |
| A4 | A4_E12 | 0.0006 | 2 | 255.644 | -6.347% | [-7.132, -5.578]% | 16143 |
| A6 | A6_E12 | 0.0006 | 1 | 265.774 | -10.561% | [-11.629, -9.561]% | 16742 |

## Best repeatedly measured checkpoint per recipe

The shared E4 parent is a valid stopping option for every recipe. Baseline: `A0_E12`. These are development-selected measured checkpoints, not an unbiased final test or an exhaustive search over stopping points.

| Recipe | Checkpoint | LR | Passes | Native seconds | Latency reduction vs A0 | Paired 95% interval | Calls |
|---|---|---:|---:|---:|---:|---:|---:|
| A3 | A3_E12 | 0.00015 | 2 | 238.030 | +0.980% | [+0.263, +1.655]% | 14999 |
| A5 | A5_E12 | 0.00015 | 4 | 238.888 | +0.623% | [-0.030, +1.223]% | 15031 |
| A0 | A0_E12 | 0.0003 | 2 | 240.386 | +0.000% | [+0.000, +0.000]% | 15118 |
| A2 | A2_E12 | 0.0003 | 4 | 241.422 | -0.431% | [-1.099, +0.222]% | 15187 |
| A1 | A1_E12 | 0.0003 | 1 | 241.893 | -0.627% | [-1.341, +0.051]% | 15219 |
| A4 | PARENT_E04 | 0.0003 | 2 | 247.995 | -3.165% | [-4.059, -2.307]% | 15627 |
| A6 | PARENT_E04 | 0.0003 | 2 | 247.995 | -3.165% | [-4.059, -2.307]% | 15627 |

## Next-stage recommendation

The point-ranked shortlist alongside A0 is A3, A5. This is a development shortlist, not a claim of superiority or permission to launch another stage. Recipes with decreasing latency over their last three coarse probes are A1, A4. Their raw late trends are retained in SUMMARY.json for review of a slower-improving contender; one-repeat curves alone do not establish continued improvement. Keep unresolved contenders visible when deciding the longer confirmation.

## Measurement and interpretation

Primary latency is elapsed synchronous native generation API time. It excludes surrounding trace RPCs and file handling, loading, training and predictor fitting; it is not GPU-kernel-only time or a demonstrated instrumentation-free deployment latency. Outer request time is retained separately. Ratios use summed matched per-request means over three repeats, never an average of request speedup ratios. Verification calls use one repeat-consistent trajectory per request.

Paired percentile intervals use 10,000 request-identity bootstrap draws with seed `20261203`. They describe request/timing variation conditional on these selected checkpoints. They neither quantify independent training-seed variation nor remove development-selection optimism. A point lead with an interval spanning zero is unresolved; no equivalence or forced unique winner is claimed. Learning-rate × passes does not define an equivalent AdamW trajectory.

Acceptance is accepted draft tokens divided by verification calls; output progress per call uses final output-token count. The E4 comparison is in `E4_CONTEXT.csv`; its feedback exposure differs from E12. Coarse event probes have one repeat and serve trajectory monitoring, not precise evidence for tiny timing differences.

## Output agreement and common-subset sensitivity

Cross-checkpoint canonical-output differences are recorded under the authorized reporting policy. They do not remove requests from the primary fixed-panel timing or call totals. Same-checkpoint tokens, termination and verification counts must still agree across all three activations. A difference is unclassified unless separate diagnostic evidence establishes its cause; this report does not claim strict losslessness or that every difference is numerical.

| Scope | Candidate/trial | Attempt | Executions | Canonical differences | Termination differences | Mean output/reference tokens |
|---|---|---|---:|---:|---:|---:|
| final | PARENT_E04 | current | 768 | 0 (0.00%) | 0 | 412.12/412.12 |
| final | A0_E12 | current | 768 | 9 (1.17%) | 3 | 410.87/412.12 |
| final | A0_E10 | current | 768 | 6 (0.78%) | 0 | 412.12/412.12 |
| final | A1_E12 | current | 768 | 6 (0.78%) | 0 | 412.13/412.12 |
| final | A2_E12 | current | 768 | 6 (0.78%) | 0 | 412.12/412.12 |
| final | A2_E10 | current | 768 | 9 (1.17%) | 3 | 410.87/412.12 |
| final | A3_E12 | current | 768 | 6 (0.78%) | 0 | 411.73/412.12 |
| final | A3_E10 | current | 768 | 9 (1.17%) | 3 | 410.87/412.12 |
| final | A4_E12 | current | 768 | 9 (1.17%) | 3 | 410.87/412.12 |
| final | A5_E12 | current | 768 | 6 (0.78%) | 0 | 412.12/412.12 |
| final | A5_E10 | current | 768 | 9 (1.17%) | 3 | 410.87/412.12 |
| final | A6_E12 | current | 768 | 9 (1.17%) | 3 | 410.88/412.12 |
| probe | PARENT_E04 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A0_E05 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A0_E06 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A0_E07 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A0_E08 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A0_E09 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A0_E10 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A0_E11 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A0_E12 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A1_E05 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A1_E06 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A1_E07 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A1_E08 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A1_E09 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A1_E10 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A1_E11 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A1_E12 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A2_E05 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A2_E06 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A2_E07 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A2_E08 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A2_E09 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A2_E10 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A2_E11 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A2_E12 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A3_E05 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A3_E06 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A3_E07 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A3_E08 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A3_E09 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A3_E10 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A3_E11 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A3_E12 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A4_E05 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A4_E06 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A4_E07 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A4_E08 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A4_E09 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A4_E10 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A4_E11 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A4_E12 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A5_E05 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A5_E06 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A5_E07 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A5_E08 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A5_E09 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A5_E10 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A5_E11 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A5_E12 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A6_E05 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A6_E06 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A6_E07 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A6_E08 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A6_E09 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A6_E10 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A6_E11 | current | 64 | 1 (1.56%) | 0 | 357.55/357.55 |
| probe | A6_E12 | current | 64 | 0 (0.00%) | 0 | 357.55/357.55 |
| probe | A0 | original-strict-reference | 19 | 1 (5.26%) | 0 | 333.95/333.95 |
| probe | A2 | original-strict-reference | 19 | 1 (5.26%) | 0 | 333.95/333.95 |
| probe | A3 | original-strict-reference | 19 | 1 (5.26%) | 0 | 333.95/333.95 |
| probe | A4 | original-strict-reference | 19 | 1 (5.26%) | 0 | 333.95/333.95 |
| probe | A5 | original-strict-reference | 19 | 1 (5.26%) | 0 | 333.95/333.95 |
| warmup | PARENT_E04 | reference-record-20261204-timing-PARENT_E04-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A0_E12 | reference-record-20261204-timing-A0_E12-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A0_E10 | reference-record-20261204-timing-A0_E10-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A1_E12 | reference-record-20261204-timing-A1_E12-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A2_E12 | reference-record-20261204-timing-A2_E12-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A2_E10 | reference-record-20261204-timing-A2_E10-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A3_E12 | reference-record-20261204-timing-A3_E12-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A3_E10 | reference-record-20261204-timing-A3_E10-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A4_E12 | reference-record-20261204-timing-A4_E12-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A5_E12 | reference-record-20261204-timing-A5_E12-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A5_E10 | reference-record-20261204-timing-A5_E10-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A6_E12 | reference-record-20261204-timing-A6_E12-r1 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A6_E12 | reference-record-20261204-timing-A6_E12-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A5_E10 | reference-record-20261204-timing-A5_E10-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A5_E12 | reference-record-20261204-timing-A5_E12-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A4_E12 | reference-record-20261204-timing-A4_E12-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A3_E10 | reference-record-20261204-timing-A3_E10-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A3_E12 | reference-record-20261204-timing-A3_E12-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A2_E10 | reference-record-20261204-timing-A2_E10-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A2_E12 | reference-record-20261204-timing-A2_E12-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A1_E12 | reference-record-20261204-timing-A1_E12-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A0_E10 | reference-record-20261204-timing-A0_E10-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A0_E12 | reference-record-20261204-timing-A0_E12-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | PARENT_E04 | reference-record-20261204-timing-PARENT_E04-r2 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A3_E12 | reference-record-20261204-timing-A3_E12-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A3_E10 | reference-record-20261204-timing-A3_E10-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A4_E12 | reference-record-20261204-timing-A4_E12-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A5_E12 | reference-record-20261204-timing-A5_E12-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A5_E10 | reference-record-20261204-timing-A5_E10-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A6_E12 | reference-record-20261204-timing-A6_E12-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | PARENT_E04 | reference-record-20261204-timing-PARENT_E04-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A0_E12 | reference-record-20261204-timing-A0_E12-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A0_E10 | reference-record-20261204-timing-A0_E10-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A1_E12 | reference-record-20261204-timing-A1_E12-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A2_E12 | reference-record-20261204-timing-A2_E12-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |
| warmup | A2_E10 | reference-record-20261204-timing-A2_E10-r3 | 2 | 0 (0.00%) | 0 | 266.50/266.50 |

`REFERENCE_DIFFERENCES.csv` preserves every observed differing execution, token positions/values, termination, lengths and raw/reference paths. `REFERENCE_SUMMARY.csv` and SUMMARY.json retain all scope denominators and termination counts, including warmups and preserved failed attempts. Warmups and historical failed attempts do not enter primary scores. Changes in output length or content can affect timing and call counts, so the primary result is a fixed-request comparison, not a guaranteed identical-output speedup. A resumed probe can reuse prior completed executions: their original timings and measurement_origin/reused_from fields remain explicit. Reused rows are not new generations; a preserved original and its reused representation must not be counted twice.

The common exact-canonical subset contains 252 of 256 requests across all 12 valid repeatedly measured candidates. Its status is `completed`. `EXACT_CANONICAL_SUBSET.json` seals those identities and candidate scope; `EXACT_CANONICAL_SENSITIVITY.csv` reports paired comparisons on that single common subset. Full-panel checkpoint choices, table order and baseline identities remain unchanged. This is a sensitivity analysis, not a replacement primary panel or an opportunity to select a different winner. An empty subset has no estimate or interval. Invalid/incomplete candidates are explicitly listed outside its scope; their missing trajectories cannot establish canonical agreement.

## Evidence and costs

`MATCHED_E12.csv`, `BEST_MEASURED.csv`, `EVENT_CURVES.csv`, `PER_REQUEST.csv`, `ALL_REPEATS.csv`, `REPEAT_TOTALS.csv` and `MEASUREMENT_COSTS.csv` retain the tables. `SUMMARY.json` binds checkpoint locations, parent/fork/observer checks, requested/effective recipes and separately recorded costs. `FAILURES.json` retains invalid or incomplete candidate measurement failures. Trial status is retained even when no endpoint is measurable. Monitoring cost is part of the search, not ordinary unmonitored deployment cost.

`JOB_COSTS.csv`, `EVENT_COSTS.csv` and `STARTUP_COSTS.csv` separate worker wall time, event components and disposable startup. Teacher preparation is nested inside feedback preparation. Event/component times and process elapsed time overlap; they must not be summed into a fabricated total. Summed worker wall time is not occupied GPU-card time when workers overlap on one card. `EVENT_CURVES.svg` is the standalone curve figure.

## Additional engineering qualification costs

Disposable scheduling checks are additional engineering qualification, separate from parent/trial progress and the observer-OFF control. Their actual recorded work is retained even for failed or unfavorable outcomes; planned counts never replace missing actual counts.

| Check | Retained status | Commit | Presentations | Temporary Adam steps | Startup F/B | Generations | Elapsed s | Summed worker s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| COLOCATION | completed_not_beneficial_for_training | `f73c1e82e61e3211c7e58e552ec9c48150d83fa2` | 32 | 16 | 8/8 | 0 | 244.462 | 310.589 |
| FULL_COLOCATION | completed | `e23611cffabf279b7c21187cb273931a4a216e0e` | 1024 | 512 | 8/8 | 768 | 3726.395 | 5401.078 |

`COLOCATION` is the earlier tiny training fixture; `FULL_COLOCATION` is the later complete-event check. The earlier fixture used a stricter training-plus-total-time gate; the full-event check uses total pair completion time for speed admission. Their outcomes must be interpreted under their own recorded protocols.

Summed worker wall time counts overlapping workers separately. It is neither occupied GPU-card time nor GPU-kernel time when workers share a card. Elapsed time, worker sums and phase/component timers overlap and must not be added into a fabricated total. `QUALIFICATION_COSTS.csv` carries the source paths and digests; the full supplements, including failure/retry accounting, remain in `SUMMARY.json`. All checks remain charged to the original Stage A clock.

Measured candidates: 12 of 12. Invalid/incomplete candidates: 0. No missing candidate was replaced. The implementation and this report stop at Stage A; longer confirmation requires a separately declared startup policy and follow-up decision.


## Final independent audit and delivery

All seven recipes completed E12. All 36 checkpoint-repeat batches completed: **9,216 scored generations and 72 warmups**, with no invalid or unattempted final execution and no excluded candidate. The native report checks exact tokens, termination and verification counts across each checkpoint's three repeats, as well as own-checkpoint warmup outputs. Cross-checkpoint differences remain disclosed under the authorized amended policy.

The separate CPU numerical audit independently reproduces all table means, totals, selections and prescribed confidence intervals: **108,110 checks, zero failures** (`audit/NUMERICAL_AUDIT.json`). A separate read-only audit reloaded all 9,216 raw A800 outputs and checked exact within-checkpoint tokens/termination/counts, prompt/checkpoint identity and reported timer equality: **129,026 checks, zero failures** (`RAW_REPEAT_AUDIT.json`). This is not a new native-verifier implementation or tensor replay. All 21 downloaded report files match remote SHA-256 identities before this delivery section was added. Independent reviews are delegated within the same agent team, not blinded external audits.

A3's lead over runner-up A5 is **0.359%**, with an additional descriptive paired 95% interval **[-0.056%, +0.780%]**. A3 is therefore the best observed point; its unique superiority over A5 is unresolved. A3 performs 1,024 new optimizer steps versus A5's 2,048. Their measured training-only times are approximately 4,434 and 8,867 seconds on their own feedback trajectories. No timing adjustment or manual subtraction has been applied. See `INDEPENDENT_INTERPRETATION.md` for the 11/11 statistical interpretation scan and study limits.

The separate E7 diagnosis is also charged to this campaign: **four diagnostic generations, zero Adam steps**, 139.448649 worker-seconds including 127.244063 loading seconds and 10.071335 native generation API seconds. These are separate from the co-location supplements above; `E7_DIAGNOSTIC_COSTS.json` preserves both the failed observer attempt and repaired attempt. Do not add nested timers to wall time or treat worker seconds as exact GPU occupancy. Historical failures, original clocks and unknown partial startup work remain preserved in their source reports.

The selected A3 checkpoint is a continuation from the common E4 parent: E1–E4 used LR3e-4/two passes; E5–E12 used LR1.5e-4/two passes, with full inherited Adam/RNG/predictor state. Starting LR1.5e-4 directly from released weights would be a different, untested recipe. Generated configs, sealed ID/provenance inventories and checkpoint locations are included with the delivery. No longer run, additional dataset, baseline arm, timing-interference test or refactor was launched after this screen.
