# Four-worker resource audit

Read-only A800 inspection on December 4, 2026, approximately 04:38–04:43 UTC. No GPU work, source change, cleanup or large transfer. Exact snapshots and arithmetic are in `FOUR_WORKER_RESOURCE_AUDIT.json`.

**The bounded two-worker qualification fits current host/disk capacity. Four production workers remain conditional on measured qualification and fresh host-memory admission.** Current GPU memory is not a fixed 24 GB: three inspected training snapshots were 26,221, 27,481 and 27,673 MiB. Two such snapshots fit an 80 GiB card, but neither peak VRAM nor throughput under colocation has yet been established.

## Actual phase and footprint

The original worker is PID 3902270, controlled by PID 3902149. E1–E3 completed; at 04:42:40 UTC E4 had completed 208/256 presentations and 104/128 steps. Root has arranged a supervisor-only hold, allowing the current child to finish without another job starting.

| Resource | Retained measurement |
|---|---:|
| Host physical RAM | 269.530 GB |
| Host MemAvailable | 147.253 GB |
| Current parent-family PSS / RSS | 10.288 / 10.614 GB |
| Sampled parent-family RSS peak | 22.594 GB |
| Current parent swap | 0 |
| Host swap free | 90,112 bytes |
| Disk free | 1,123.438 GB |
| Current study allocation | 34.746 GB |
| E1/E2/E3/E4 feature pools | 3.883 / 3.761 / 3.868 / 3.900 GB |
| E1/E2/E3 complete checkpoints | 6.305 / 6.306 / 6.307 GB |

Other users' service processes are substantial host-memory consumers; they were inspected only, never modified. The current container reports no memory limit and no OOM events. Do not count occupied swap as usable reserve.

## Disk admission

The feature layout is five BF16 target layers plus the final hidden layer, width 4,096: **49,152 feature bytes per token**, plus 12 bytes for IDs/mask. The largest 128 prompt lengths in the complete sealed stream total 71,355 tokens. At the unchanged 2,048 output cap, one 128-response pool therefore has a tensor bound of **16.396 GB**. File headers/metadata need a small allowance beyond that bound.

Use actual, already completed parent pool sizes instead of multiplying that pessimistic bound by four:

| Peak allocation component | GB |
|---|---:|
| 61 complete event checkpoints × 6.33 GB forecast | 386.130 |
| Four fixed parent feature pools | 15.412 |
| One protected OFF qualification pool, worst case | 16.396 |
| Eight branch pools: four live plus previous-boundary overlap | 131.169 |
| Compact evidence, caches and metadata allowance | 35.000 |
| New colocation qualification allowance | 30.000 |
| **Projected campaign peak** | **614.107** |

This is **35.893 GB below the existing 650 GB envelope** and forecasts approximately **544.077 GB free**, above the unchanged 400 GB reserve. The 6.33 GB checkpoint value is a forecast from observed states and cumulative metadata growth, not a strict mathematical ceiling. Recheck actual growth and current disk admission before each new job.

The four disposable test states account for roughly 25.3 GB within the 30 GB allowance. The four long E4 feedback responses are reused read-only, so they add no feature copy. Retire disposable tensors only after exact comparison and preserved compact evidence. Pending checkpoint publication is the new checkpoint before rename; it does not duplicate that same checkpoint. Previous event checkpoints remain included in the 61 total.

This envelope requires prompt retirement of completed branch feature payloads under the existing audit. If more than two feature pools per active worker accumulate, or a worker stalls between publication and retirement, revise admission before starting another worker. Never delete needed checkpoints to force admission.

## Host RAM admission

The root's bounded-test working allowance is 90 GB for two concurrent workers plus 32 GB headroom, or **122 GB**, below current 147.253 GB available. That test is admitted on this snapshot.

Four ordinary-sized jobs at the measured 22.594 GB family peak, plus 1 GB per job for later cumulative history and 32 GB headroom, require **126.376 GB**. That fits current availability. A deliberately conservative adjustment for all four pools reaching the full 16.396 GB bound instead of the observed 3.900 GB raises the requirement to **176.360 GB**, which does not fit current availability even after the current parent's approximately 10.3 GB PSS is released.

The conservative model counts all mapped feature pages as resident at once. Actual feedback uses `torch.load(..., mmap=True)` and pages can be reclaimed, so it is not proof of inevitable OOM. Conversely, a four-response fixture does not qualify the host footprint of four 128-response pools. Admit four production workers only with fresh available-memory measurements, observed full-pool sizes and phase-aware scheduling; preserve 32 GB headroom and fall back to fewer simultaneous phases when the envelope does not fit. No scientific setting needs to change.

## Lifecycle review

- `training/batches.py` maps one event's feedback on CPU; `training/model.py` moves one response to GPU at a time. The target's full 8B backbone is absent from the trainer.
- `training/trainer.py` frees each response graph and zeros gradients after each Adam step. More passes increase work, not retained graph count.
- `online/workflow.py` closes serving before GPU training, deletes the feedback pool before publication, and parks model/Adam on CPU for serving. Fixed parked model plus BF16 Adam tensors are approximately **8.781 GB**.
- Cumulative predictor examples, fits and deep copies grow on CPU. Checkpoint storage grows with each retained event. These are separate from GPU gradient memory.
- E1/E2/E3 training allocated peaks were 20.717/20.725/20.811 GB. There is no demonstrated event-by-event GPU-history leak, but CUDA reservation, compiled shape caches and non-Torch memory can grow as longer inputs appear. Device snapshots already exceed the earlier 24 GB assumption.

## Source-safe takeover

Keep the old source and active parent immutable. Hold only the identity-verified old supervisor, not the worker's separate process group. Let E4 finish its predictor fit, publication and final evaluation; require its completed worker receipt and no ongoing child GPU work before takeover.

Run the bounded comparison from an isolated published source revision, recording E4's original `8646fdd` provenance. Preserve the original clock, all campaign snapshots and failed costs. If colocation is rejected or not beneficial, resume the unchanged held supervisor after disposable jobs exit. If enabled, use an explicit continuation/adoption path rather than replacing `CAMPAIGN.json` as though this were a new run.

The existing inline development observer has no cross-worker quiet barrier. New scheduling must keep **selection probes as well as final measurements** quiet across both cards, and keep artifact transfers/retirement hashing outside those timing windows.

Two harmless read-only inspection errors are recorded in the JSON: an absent unqualified `python` command and an obsolete `features.json` lookup. They performed no model work; subsequent inspection used `/usr/bin/python3`, source configuration and the current compact record format.
