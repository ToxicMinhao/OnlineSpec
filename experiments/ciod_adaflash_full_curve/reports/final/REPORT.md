# CIOD and active-head AdaFlash: completed E0–E58 comparison

## Material Passport

- Date: December 6, 2026. Dataset: OpenCodeInstruct. Status: both prescribed campaigns completed.
- Scope: publication and CPU audit of retained A800 measurements; no additional training or generation.
- Verification status: **ANALYZED** under ARS validate mode. Numerical totals and the reported interval were independently recomputed; this publication did not reproduce the complete model experiment.
- Original CIOD execution base: `f76d4b391acb343152b6d54758f86bbd6035f881`. Resumed CIOD/Ada execution is the authenticated 113-file snapshot, manifest SHA-256 `ea0b7f4d9de7d15ebf099ca9062a82a7c6b94c3615327544d65c99bd19d41526`.
- Exact snapshot archived at publication commit **`f1973d76a30df3310b014d840c5dcc810d55ebfd`** in [execution_source.tar.gz](../../evidence/execution_source.tar.gz), verified against local and remote files in [source audit](../../evidence/SOURCE_ARCHIVE_AUDIT.json). This commit archives the executed files retrospectively; it is not presented as the original unmodified execution commit.

## Answer and frozen-baseline comparison

CIOD gains are visible in the first event, reach **1.086× by E12** and **1.103× by E20**, and satisfy the predefined sustained-plateau rule at **E37**. E37 captures **91.7% of the absolute E0-to-E58 time saving** in the single-sweep curve. Four paired repeats show that the remaining 21 events still yield **1.0023% less native serving time**, with a paired 95% interval of **[0.2452%, 1.6736%]**. Thus E37 is a practical diminishing-returns point for this run, not proof of convergence or equivalence to E58.

Both methods completed 58 events: **7,424 feedback responses, 14,848 training presentations and 7,424 AdamW updates per method**. Each has all 59 E0–E58 evaluations on the same 256 development prompts. These are 15,104 valid scored generations per method.

| Configuration | Verification calls | Native seconds | Accepted draft tokens/call | Output tokens | Speedup vs standard frozen DFlash |
|---|---:|---:|---:|---:|---:|
| Frozen released DFlash E0 | 16,334 | 257.950340 | 5.458124 | 105,504 | 1.000000× |
| CIOD E58 | 14,337 | 227.497262 | 6.358025 | 105,504 | 1.133861× |
| AdaFlash E58, active length head | 15,610 | 356.426939 | 5.799039 | 106,162 | 0.723712× |

All rows use the original single-sweep curve measurements. CIOD has **12.2260% fewer calls and 11.8058% less native time** than standard frozen DFlash. AdaFlash has **4.4325% fewer calls but 38.1766% more native time** than that frozen reference in this configured implementation. At E58, CIOD has **8.1550% fewer calls and 36.1728% less native time** than active-head AdaFlash.

AdaFlash's own E0 includes a fresh, randomly initialized active length head: 18,872 calls and 451.145305 seconds. Its **1.265744× own-E0 improvement** is not speedup over ordinary frozen DFlash. The ordinary frozen reference is CIOD E0, with fixed-width verification and no online updates. CIOD and this reference ran on GPU0; AdaFlash ran on GPU1. The E58 methods also produce 105,504 versus 106,162 output tokens. This is a descriptive comparison of the configured systems, not an isolated loss comparison, equal-output workload claim or paired cross-method confidence interval. The timing gap already exists at E0; this campaign does not identify its component-level cause.

![Every-event metrics](full_curves.png)

## When is enough training enough to see speedup?

| CIOD checkpoint | Cumulative feedback responses / Adam steps | Native seconds | Speedup vs frozen | Share of final absolute time saving |
|---|---:|---:|---:|---:|
| E0 | 0 | 257.950 | 1.000× | 0.0% |
| E1 | 128 | 250.691 | 1.029× | 23.8% |
| E4 | 512 | 245.005 | 1.053× | 42.5% |
| E10 | 1,280 | 238.449 | 1.082× | 64.0% |
| E12 | 1,536 | 237.433 | 1.086× | 67.4% |
| E20 | 2,560 | 233.924 | 1.103× | 78.9% |
| E30 | 3,840 | 232.763 | 1.108× | 82.7% |
| E37 | 4,736 | 230.025 | 1.121× | 91.7% |
| E58 | 7,424 | 227.497 | 1.134× | 100.0% |

The first visible improvement is **E1**, a single-sweep observation of 1.029×. **E12–E20 already demonstrate a substantial part of the observed curve**, while E37 is the first checkpoint satisfying the sustained-plateau rule. These early checkpoints have no separate repeated-timing interval in this campaign. The saving-share column is a post-hoc descriptive ratio `(T0 - Tk) / (T0 - T58)`, not a prespecified stopping threshold.

The plateau rule was fixed before selecting a checkpoint: after all E0–E58 measurements, scan k=1…49; require the maximum/minimum of the five times E_k…E_(k+4) to be at most 1.01. Let m be their median. Every later five-event rolling median, with start k+1…54, must stay in [m/1.01, m×1.01]. Select the earliest qualifying k. Training never stopped early. [All candidate decisions](ciod_full_curve_20261205/analysis/selection.json) are retained.

**AdaFlash has no qualifying plateau under this same rule.** Its conditional repeat phase correctly records `skipped_no_plateau`, with zero additional planned or completed generations. This is a completed test with no qualifying selection, not an unfinished run. It does not prove that AdaFlash cannot converge.

![CIOD plateau](ciod_plateau.png)

## What E38–E58 actually bought

The final CIOD measurement uses four pairs, ordered AB, BA, AB, BA, with A=E37 and B=E58. Each activation evaluates all 256 prompts; prompt rotations are 0, 64, 128 and 192, matched within each pair. Total: **2,048 scored generations**, no extra generation warmups or optimizer updates.

| Pair | Checkpoint | Native seconds | Outer request seconds | Loading seconds |
|---:|---|---:|---:|---:|
| 1 | E37 | 230.385323 | 232.427310 | 29.177 |
| 1 | E58 | 227.781012 | 229.699559 | 25.369 |
| 2 | E58 | 227.629634 | 229.582448 | 25.482 |
| 2 | E37 | 229.786280 | 231.820757 | 24.877 |
| 3 | E37 | 230.441919 | 232.423229 | 25.510 |
| 3 | E58 | 228.070359 | 230.114646 | 25.286 |
| 4 | E58 | 227.948928 | 229.949184 | 25.462 |
| 4 | E37 | 230.044358 | 232.066307 | 25.084 |

| Four-repeat request-mean total | E37 | E58 |
|---|---:|---:|
| Native seconds | 230.164470 | 227.857483 |
| Verification calls | 14,494 | 14,337 |
| Accepted draft tokens/call | 6.255830 | 6.358025 |
| Output tokens | 105,183 | 105,504 |

E58 uses 157 fewer verification calls (**1.0832%**) and 2.306987 fewer native seconds over the panel. The **1.0023% time reduction, 95% interval [0.2452%, 1.6736%]**, comes from 10,000 paired request-bootstrap draws, seed 20261205, after averaging each request's four timings. It is conditional on these trained checkpoints and this reused development panel; it does not include training-seed or checkpoint-selection uncertainty. The extra 21 events use **2,688 additional feedback responses and Adam steps**, with **3.291 hours of measured ordinary training-loop time**, excluding other adaptation costs. This establishes a small remaining endpoint gain, not exact convergence.

All requests are retained. Within either checkpoint, output tokens, termination and calls are stable across its four repeats. Across E37 and E58, one request differs in output and termination in all four pairs (4/1,024 paired executions). Those changes can affect the measured workload and are not filtered out.

## Recipe and measurement boundaries

- Both methods start from the same released Qwen3-8B/DFlash foundation and seed 17, with a fresh optimizer. They independently collect feedback using their current draft. They share the ordered OpenCodeInstruct prompt stream and fixed development panel, not necessarily identical generated feedback tokens. This is a reused development panel, not fresh confirmation data. The 58 events correspond to 7,424 eligible responses, not the full OpenCodeInstruct dataset.
- Draft LR is **1.5e-4 from E1 through E58**, with 128 responses/event, two passes, microbatch 1, accumulation 2, at most 512 sampled anchors/response, eight-block projection chunks, BF16 AdamW/probabilities, weight decay 0.01, clipping 1.0, positional decay 7 and Flex training attention. E4 has no special role.
- CIOD uses the qualified COMMON_SCORE adaptive-continuation implementation. AdaFlash uses its migrated mixture OPD/reverse-KL and repository-aligned clipping plus an active length head. The head is randomly initialized and trained online at LR 2e-4, threshold rate 1.3; it physically shortens target verification to lengths 2–16 while retaining the full draft block. This is not the author's offline-pretrained head protocol or a complete reproduction of the paper's default concurrency-one setting.
- Serving uses the same qualified SGLang/FA3 stack, BF16, greedy decoding, a 16-position draft block, 2,048 output tokens or EOS, context 4,096 and concurrency 1. The sealed CUDA-graph policy remains unchanged. Collection/training can overlap across the two cards; timed evaluation requires exclusive access with the other method parked. No latency has been manually corrected.
- **Native time** is synchronous `Engine.generate` time. It excludes model loading, training, feedback/teacher preparation and surrounding trace/IPC/file work outside that call. It includes the call’s internal scheduling and instrumentation; it is not pure GPU kernel time. Outer request time is also recorded, without relabeling the difference as pure cache-maintenance time. Speedup is the ratio of summed native times on the matched prompts, `T_E0/T_Ek`, not the mean of per-request speedups or acceleration over target-only decoding.
- Cross-checkpoint output changes are recorded without blocking valid native decoding or removing unfavorable requests. This does not prove numerical differences are harmless or constitute an independent target-only correctness reference.

Exact [CIOD configuration](../../evidence/run_receipts/ciod/config.toml), [AdaFlash configuration](../../evidence/run_receipts/adaflash/config.toml), [input seal](../../evidence/run_receipts/ciod/INPUT_SEAL.json), [model/runtime preflight](../../evidence/run_receipts/ciod/PREFLIGHT.json) and [launch review](../../evidence/LAUNCH_CODE_REVIEW.json) are included. Runtime pins are Torch 2.13.0, Transformers 5.12.1 and SGLang 0.5.18; model files are content-bound in the preflight.

## Costs, failures and retained states

These totals preserve each runner's original timer boundaries. Teacher preparation is nested inside CIOD feedback preparation; do not add it twice. Timer fields can overlap and are not an additive reconstruction of elapsed campaign time. The native serving gains above do not establish a training-inclusive speedup.

| Method | Recorded component | Sum over 58 events (seconds) |
|---|---|---:|
| CIOD | `collection_seconds` | 7709.001 |
| CIOD | `feedback_preparation_seconds` | 1081.237 |
| CIOD | `predictor_after_seconds` | 622.708 |
| CIOD | `predictor_before_seconds` | 726.342 |
| CIOD | `predictor_fit_seconds` | 18.395 |
| CIOD | `publication_and_offload_seconds` | 1090.374 |
| CIOD | `serving_loading_seconds` | 1488.996 |
| CIOD | `serving_shutdown_seconds` | 25.538 |
| CIOD | `teacher_preparation_seconds_nested` | 1056.468 |
| CIOD | `training_activation_seconds` | 135.877 |
| CIOD | `training_seconds` | 32565.667 |
| ADAFLASH | `collection_seconds` | 11564.722 |
| ADAFLASH | `feedback_preparation_seconds` | 1101.855 |
| ADAFLASH | `observer_seconds` | 1498.274 |
| ADAFLASH | `publication_seconds` | 742.489 |
| ADAFLASH | `startup_seconds` | 8.096 |
| ADAFLASH | `training_seconds` | 27537.124 |

| Method | Maximum reported training allocation (GiB) |
|---|---:|
| CIOD | 19.414 |
| ADAFLASH | 19.283 |

The allocation measure comes from per-event CUDA training receipts, not total device use in `nvidia-smi`. CIOD's original elapsed campaign was about 30.565 hours including the failure/repair wait (24.451 hours after resume); AdaFlash's elapsed campaign was about 26.235 hours. Queue waits, initialization, evaluation and artifact operations are distinct from native generation. [Completion receipt](COMPLETION_SNAPSHOT.json) and per-event cost tables retain the original accounting.

CIOD originally stopped during E10 evaluation because request completion could race scheduler cleanup. The repaired hook uses the actual completed request. Three separately accounted diagnostic generations reproduced/fixed the race, with zero Adam steps. Resume restored E10's complete state and reused 27 valid evaluation records; E1–E10 training was not repeated. The failed attempt, original clock and qualification evidence are preserved in the [launch/resume receipts](../../evidence/CIOD_RESUME_CHECKS.json). The source archive includes the narrow repair and scheduling wrappers; neither learning recipe changed.

All 58 serving exports per method remain listed in [CIOD checkpoint locations](ciod_full_curve_20261205/analysis/checkpoint_locations.csv) and [AdaFlash checkpoint locations](adaflash_full_curve_20261205/analysis/checkpoint_locations.csv). Some obsolete optimizer/RNG recovery states and consumed feature tensors were retired under the authorized policy; retired states are deleted, not archived. Their lost exact-resume capability and receipt paths are explicit. Complete raw traces and remaining recovery states stay on A800; this publication contains compact metrics and provenance, not model weights or private prompts. At publication retrieval, both GPUs were idle and A800 had 487.466 GB free, preserving the 400 GB reserve. No cleanup or GPU execution was performed for this publication.

## Audit and artifact index

- [All-event metrics](all_event_metrics.csv): all 118 method/event points, including native/outer time, calls, accepted tokens and accepted/call, output count, cumulative responses, presentations, optimizer updates, own-E0 and common-frozen speedups.
- [All curve request records](curve_per_request.csv): 30,208 rows, including IDs, termination, validity and raw timers; [all final repeat records](remeasurement_all_repeats.csv): 2,048 rows.
- [CIOD complete generated report](ciod_full_curve_20261205/analysis/REPORT.md) and [AdaFlash complete generated report](adaflash_full_curve_20261205/analysis/REPORT.md): every event, costs and checkpoint locations. Original generated artifacts are retained unchanged; this publication adds plots that the remote environment could not render.
- [Confidence interval CSV](confidence_intervals.csv), [milestone CSV](ciod_milestones.csv), [repeat request means](ciod_full_curve_20261205/analysis/remeasurement_requests.csv), [activation/loading records](ciod_full_curve_20261205/analysis/remeasurement_activations.csv).
- [Independent raw recount](RAW_RECOUNT_AUDIT.json): 2,560 full raw executions (both E58 sweeps and all CIOD repeats), with prompt, token-length, trace-count, acceptance, termination and timer reconciliation; zero discrepancies. The retained analyses also report raw verification of all curve points.
- [Publication numerical audit](PUBLICATION_NUMERICAL_AUDIT.json): all 118 curve totals and eight repeat activations reconciled against 32,256 exported request records; paired interval independently recomputed. [Statistical interpretation audit](STATISTICAL_AUDIT.md) covers all 11 ARS fallacy categories.
- The independent reviews are separate assignments within the same agent team, not external or blinded certification. No full model rerun was performed during publication. One training seed, one reused panel, varying output lengths, hardware identity and the active-head policy limit generalization and causal attribution. No automatic follow-up or research-stage transition follows this report.
