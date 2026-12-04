# CIOD full-event co-location qualification

Correctness and memory checks passed, but two workers sharing one card finished the full pair **30.005 seconds later (+1.654%)**. Higher density is therefore not enabled. The seven Stage A recipes continue with one worker per physical GPU and globally uncontended selection probes and final timing.

Execution commit: `e23611cffabf279b7c21187cb273931a4a216e0e`. Source plan commit: `e23611cffabf279b7c21187cb273931a4a216e0e`.

Four disposable E4→E5 A0 clones run the same collection, training, predictor refit and quiet 64-request probe. The speed criterion is total two-worker completion time, including lease waits, startup and publication. Training-only speed is descriptive and is not a separate admission requirement.

| Pair | Complete elapsed seconds |
|---|---:|
| Serial pair | 1,814.017 |
| Concurrent pair | 1,844.022 |

Total completion-time reduction: **-1.654%**. This is one ordered serial/concurrent measurement, without an uncertainty interval or repeated timing trial.

Exact correctness: `True`; resources: `True`; shorter complete time: `False`.

| Worker | Status | Elapsed s | Training s | Collection s | Startup s | Predictor before/after s | Publication s | Final probe elapsed s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| serial-a | completed | 907.373 | 560.159 | 135.994 | 9.046 | 14.744/10.651 | 16.818 | 88.588 |
| serial-b | completed | 901.361 | 556.858 | 135.606 | 9.030 | 14.677/10.721 | 15.836 | 89.107 |
| concurrent-a | completed | 1,840.756 | 1,127.111 | 204.303 | 14.540 | 19.647/10.701 | 17.362 | 88.884 |
| concurrent-b | completed | 1,751.588 | 1,244.776 | 135.952 | 16.422 | 22.358/15.524 | 16.873 | 88.809 |

Component timers overlap and do not sum to pair elapsed. Full component, fit, native/request timing and lease-wait records are in COST_SUPPLEMENT.json.

| Work across four clones | Recorded | Planned |
|---|---:|---:|
| eligible feedback | 512 | 512 |
| presentations | 1,024 | 1,024 |
| adam steps | 512 | 512 |
| startup forwards | 8 | 8 |
| startup backwards | 8 | 8 |
| startup adam steps | 0 | 0 |
| predictor response forwards | 512 | 512 |
| evaluation generations | 256 | 256 |

Actual saved feedback generations: **512**, including **0** ineligible responses. Complete-response generations: **768** (768 expected when every feedback response is eligible). No new generation warmups or parent E4 probe belong to this test. Incomplete attempts retain unknown work explicitly.

Exact comparisons include native draft traces, canonical output/termination, captured BF16 feature tensors, training losses/anchors, model weights, Adam/RNG state and cumulative predictor data/coefficients. Only authenticated session/path identities and documented timing/memory fields are excluded.

- `ORIGINAL_PATH_PARITY.json`: `passed`, counts `{'tensors': 234, 'scalars': 2800350, 'scalar_mismatches': 0}`.
- `COMPARE_serial-b.json`: `passed`, counts `{'tensors': 746, 'scalars': 4481745, 'scalar_mismatches': 0}`.
- `COMPARE_concurrent-a.json`: `passed`, counts `{'tensors': 746, 'scalars': 4481745, 'scalar_mismatches': 0}`.
- `COMPARE_concurrent-b.json`: `passed`, counts `{'tensors': 746, 'scalars': 4481745, 'scalar_mismatches': 0}`.

Quiet-phase proof is independently replayed from ordered lease logs: exclusive serving requires no active worker on either card; collection becomes shared only after an atomic downgrade; all final probes remain exclusive. The audit checks capacity, identities, release matching, queue fairness and empty final leases.
- Capacity 1: `passed`, peak concurrent leases `{'GPU-9986735a-3e68-d1bd-5998-9634ef24341e': 1}`.
- Capacity 2: `passed`, peak concurrent leases `{'GPU-9986735a-3e68-d1bd-5998-9634ef24341e': 2}`.

The separate [CPU audit](INDEPENDENT_AUDIT.json) reports **2,617 checks, 0 failures**, status `passed`. It took **112.178 seconds** after the native controller ended. This audit cost is separate from the native RUN elapsed **3,726.395 seconds**, both pair timings and the summed worker time. Its code identity and PLAN/COMPARISON content bindings are preserved in COST_SUPPLEMENT.json; it adds no experiment generations or optimizer steps.

Minimum GPU headroom: 30,885 MiB; minimum host available: 127.178 GB. Samples are spaced 0.5 seconds and can miss transients; event allocator peaks remain recorded. The 400 GB disk reserve remains a runtime gate.

The Stage A clock remains `1796354842.4341507`; elapsed at this attempt's end/snapshot is 3.211 hours. This is additional qualification work, not a replacement for earlier failed startup, ON/OFF or tiny co-location costs.

Current attempt status: `completed`; error: `None`; cleanup errors: `[]`.
- Retained [earlier small check](../colocation/REPORT.md): status `completed_not_beneficial_for_training`, elapsed `244.4618535041809`, error `None`. Its receipt is preserved separately; it is not counted as zero or silently replaced.

This scheduling result concerns the tested full A0 event and these fixed inputs. It does not establish every recipe's memory safety or the complete eight-event campaign speedup. CPU startup cache order and phase contention remain part of this one comparison; no result-driven retries are justified.

## Main campaign continuation and storage

The main campaign resumed at execution commit `3f97e8c8abef839a080647e757d4cec7c3fd5b27`, with one worker per physical A800 and exclusive selection/final timing. Its qualified scientific source, settings, panels, original clock and completed E4/E5 work are unchanged. A0 continues from its completed E5; A2 starts its prescribed E4 fork on the other card. No qualification or completed main optimizer steps were repeated. The controller handoff and source identities are in [CONTINUATION.json](CONTINUATION.json); the observed running jobs are in [CONTINUATION_STATUS.json](CONTINUATION_STATUS.json). All 146 continuation CPU tests passed on A800. Scheduling guards also cover initial CPU checkpoint loading and wait for surviving child processes before releasing a failed worker's lease.

After the raw compact evidence archive was copied to Fenrir and its digest verified, 520 disposable checkpoint/feature files totaling **40.980 GB** were retired. Observed free disk increased by **40.923 GB**, from 1,054.786 GB to **1,095.710 GB**. The free-space change is reported separately because this is shared storage. Original E4 and main A0 E5 states remain intact. Deleted temporary recovery/feature tensors are not archived; their literal replay/resume capability is lost. Full raw compact results, audit evidence and an exact retirement ledger remain retained. See [RETIREMENT_SUMMARY.json](RETIREMENT_SUMMARY.json) and [RAW_EVIDENCE.json](RAW_EVIDENCE.json).

This completes the authorized full-event scheduling check. The seven-trial Stage A campaign remains in progress; this report does not select a CIOD learning recipe.
