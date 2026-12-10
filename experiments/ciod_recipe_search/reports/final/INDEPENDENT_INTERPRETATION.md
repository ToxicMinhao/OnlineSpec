# CIOD Stage A independent interpretation

Verification status: ANALYZED. The reported tables, request averages and selected bootstrap comparisons were independently recalculated on CPU. No native model execution was repeated. This is a separately delegated review within the same agent team, not blinded external review.

## Finding

A3 E12 is the fastest measured point in both prespecified views: constant LR 1.5e-4 and two passes per event, continued from the common E4 state through E12. It saves 0.980229% of native generation API time versus A0 E12 (LR 3e-4, two passes), with the prespecified paired request-bootstrap 95% interval [0.262740%, 1.654587%]. Calls fall from 15,118 to 14,999, a 0.787141% reduction; 128 requests improve, 83 regress and 45 tie (358 gross calls saved, 239 added).

A5 E12 (LR 1.5e-4, four passes) is the point runner-up: 0.623333% less time versus A0, with an interval spanning zero. A separately computed descriptive A3-versus-A5 comparison gives 0.359135% less time, 95% interval [-0.056075%, 0.779597%]. Therefore A3 is the best observed configuration within this tested short-horizon range; its superiority over A5 is unresolved. No unique statistical winner or equivalence is established. The parent E4 is faster than A4/A6's trained endpoints, so the best-measured view correctly selects E4 for those two recipes.

## Completion and validity

SUMMARY.json reports completed, no candidate failures and no reference-evidence failures. All seven trajectories reached E12; all 12 measured candidates have three repeats. The downloaded ALL_REPEATS.csv has 9,216 scored rows forming 3,072 candidate/request groups. Independent table checks confirm each group has exactly repeats 1/2/3, all rows valid, and repeated termination, output length, verification counts, accepted tokens and committed progress agree. All PER_REQUEST.csv latency means reproduce within 1e-12. Full token equality is supported by the native report's raw-record validation implementation, not a second local raw-token audit in this review.

Cross-checkpoint outputs are not universally identical: 84 final execution rows differ from the E4 canonical output, including 18 termination differences; these counts include three repeats per differing request/checkpoint. They remain in the primary panel under the authorized record-only policy. The common exact-output sensitivity panel has 252/256 requests across all 12 candidates, preserves the full-panel selections, and gives A3 versus A0 a 1.185995% reduction [0.603148%, 1.789310%]. The reported advantage therefore is not explained solely by the excluded output variants. This sensitivity does not establish that every output difference is harmless or prove target-only losslessness.

## Costs and scope

A0/A3 each perform 1,024 new Adam steps over E5–E12; A5 performs 2,048. Their summed training-only timers are 4,448.168 / 4,434.059 / 8,867.115 seconds, respectively. These are actual trajectory costs on each arm's own feedback, not a matched-batch engineering benchmark. A3 has a favorable observed point/cost tradeoff against A5, but do not convert that into a proved uniform dominance claim.

The reported 61,556.052-second campaign wall timer includes qualification, waits, training, monitoring and final timing. The 87,595.144 summed job-seconds are worker process wall time, not directly GPU occupancy, and component timers overlap. The separate E7 diagnostic's four generations and its retained cost must remain in the complete campaign accounting; the automatic supplement list covers co-location checks but should not silently replace that diagnostic evidence. No arbitrary interference correction was applied to serving times.

## Statistical and methodological scan: 11/11 checked

1. Simpson's paradox: pooled ratio is the prespecified aggregate; request wins/losses are separately reported. No subgroup-generalization claim is made.
2. Ecological fallacy: no inference that every request benefits; 83 regressions remain visible for A3 versus A0.
3. Berkson/selection bias: checkpoint selection uses development performance; results are conditional on this selected panel and recipe range.
4. Collider bias: the exact-output subset is a post-execution sensitivity, not the primary estimate or a reselection opportunity.
5. Base-rate neglect: acceptance and comparison denominators are explicit; diagnostic-classifier claims are not at issue.
6. Regression to the mean: earlier checkpoints enter repeated measurement after coarse-probe selection; repeated measures help but do not remove stopping-selection optimism.
7. Survivorship bias: all seven endpoints and all 12 candidates are retained; no invalid candidate is silently replaced. Historical failed probes remain recorded.
8. Look-elsewhere effect: multiple recipes/checkpoints are compared; 95% intervals are unadjusted and conditional, not familywise guarantees.
9. Forking paths: the output-agreement amendment was made after failure and disclosed. Full-panel selection remains fixed; the common-output sensitivity does not select a new winner.
10. Causal overclaim: the experiment compares complete recipes with own causal feedback. It does not isolate individual optimizer, response-content or predictor mechanisms, or establish deployment/training-inclusive speedup.
11. Reverse causality: temporal continuation is explicit; no reverse-causal interpretation is required. One parent/seed and E12 horizon do not establish longer-run or initialization robustness.

Sources: report/REPORT.md, SUMMARY.json, MATCHED_E12.csv, BEST_MEASURED.csv, PER_REQUEST.csv, ALL_REPEATS.csv, EVENT_COSTS.csv, EXACT_CANONICAL_SUBSET.json; implementation experiments/ciod_recipe_search/report.py. Recalculated selected comparisons are saved in INDEPENDENT_INTERPRETATION_NUMBERS.json. No code, algorithm, data, settings or production state was changed.
