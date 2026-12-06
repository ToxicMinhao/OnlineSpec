# Statistical interpretation audit

## Material Passport

Mode: ARS experiment-agent / validate. Verification status: ANALYZED. Completed measurements were numerically recomputed; no new model experiment was executed. Source is the E0–E58 CIOD/AdaFlash final package. Source archive commit: f1973d76a30df3310b014d840c5dcc810d55ebfd.

All 11 ARS statistical-fallacy categories checked:

| Category | Assessment and reporting constraint |
|---|---|
| Simpson's paradox | Only one fixed dataset/panel is pooled. No across-dataset or subgroup-generalization claim; request-level rows remain available. |
| Ecological fallacy | Pooled time/call gains do not imply every request improves. No individual-request claim from totals. |
| Berkson's paradox | The reused, eligible development panel is selected data; inference is scoped to it, not all coding requests. |
| Collider bias | No output-length-conditioned primary subset or response-quality adjustment was used. Output differences are preserved. |
| Base-rate neglect | No diagnostic classification-accuracy claim is made; timing and count denominators are explicit. |
| Regression to the mean | E37 is selected from the complete noisy curve under a fixed rule; repeats reduce timing noise but do not remove selection uncertainty. |
| Survivorship bias | Both completed methods, all 59 points and all valid requests are reported. Original CIOD failure and its repair are disclosed; no favorable-request replacement. Ada's no-plateau outcome is retained. |
| Look-elsewhere effect | All checkpoints and the prespecified plateau decisions are available. No claim that the lowest single-sweep point is a unique optimum. The paired interval is unadjusted and conditional on selection. |
| Garden of forking paths | Fixed plateau rule and unchanged recipes are preserved. Milestone saving shares are explicitly post-hoc descriptive summaries. No new threshold or retuning. |
| Correlation versus causation | Different GPU cards, active-head policies, own feedback and output lengths prevent attributing the cross-method timing gap solely to the loss. The study reports configured-system performance. |
| Reverse causality | Checkpoint production precedes evaluation; no evaluation feedback trains these checkpoints. This chronology does not itself isolate why the methods differ. |

The paired CIOD interval covers paired-request resampling after four-repeat averaging, not training-seed, population, hardware or checkpoint-selection uncertainty. A small positive E37-to-E58 gain is compatible with practical diminishing returns, not exact convergence or equivalence. Ada's failure to meet the heuristic does not prove absence of convergence. No CIOD-versus-AdaFlash confidence interval is claimed. Native serving gains are not training-inclusive speedups.
