# CIOD Stage A: bounded co-location check

## Material Passport

- Status: **completed; correctness and resources pass; higher density not admitted**.
- Native qualification execution: `f73c1e82e61e3211c7e58e552ec9c48150d83fa2`.
- Parent and continuing main campaign: `8646fddf25e628f9d4a5515810edb5b6b679b81d`.
- Platform: A800 80 GB, physical GPU0 (`GPU-9986735a-3e68-d1bd-5998-9634ef24341e`).
- Review: ARS experiment/run workflow and separately delegated same-team source/result audits; not a blinded external audit.

## Decision

Keep **one trial per GPU**. Co-location preserved the tested training results and
fit comfortably in memory, but reduced aggregate training throughput by
**10.4109%**. It did not satisfy the prespecified requirement to improve both
training and complete-worker throughput.

| Equal work completed | Two serial copies | Concurrent pair | Result |
|---|---:|---:|---|
| Synchronized training | 48.767310 s | 54.434430 s | 11.6207% longer; 0.895891× throughput |
| Complete worker intervals | 117.420158 s | 96.888113 s | 17.4860% shorter; 1.211915× throughput |

The short-fixture total-time gain is real for this measurement. It includes
overlapping restoration, startup and persistence. That does not demonstrate a
speedup for long trajectories dominated by repeated training. Serial startup
times were 24.166857 and 10.261799 seconds; concurrent startups were 17.991937
and 18.022715 seconds. Fixed execution order and compiler/cache history limit
the estimate. No timing repeat was added to seek a favorable outcome.

## What was checked

The complete shared E4 checkpoint passed its native parent evaluation and CPU
recovery audit: 512 eligible responses, 1,024 presentations, 512 Adam steps and
valid P4 history. Four longest complete E4 responses with at least 512 eligible
anchors were selected by length then ID, without selecting on loss/performance.
Their complete context lengths are 1,904, 1,363, 1,230 and 1,152 tokens.

Four independent disposable copies restored the same E4 weights, Adam state,
RNG and fixed P4. Each ran the unchanged two-pass A0 recipe on those four
responses: full native conditioning, 512-anchor cap, accumulation two, LR3e-4,
BF16/Flex, the same CIOD objective and ordinary disposable startup. Two copies
ran serially; two then shared GPU0. Both concurrent startups reached READY before
an automatic common start; the two-second coordination wait is charged to their
complete-worker cost. Serial copies start immediately when ready.

All final draft/Adam/RNG/predictor states and presentation logs match exactly.
The execution comparator checked 702 tensors and 5,964,984 scalar values, with
zero discrepancies. The independent audit passed 85 checks and separately
compared 702 tensors, 5,952,168 state scalars and exact presentation logs without
calling the production comparison helper. Full hashes confirm that the retained
E4 checkpoint files remained unchanged. All 83 focused CPU tests passed on A800.

## Resources, costs and limits

- Maximum sampled combined GPU use: **42,631 MiB**; minimum free **39,289 MiB**.
- Minimum sampled available host RAM: **130.134 GB**.
- Resource gates: at least 8 GiB GPU headroom and 32 GB host headroom. Samples
  are spaced 0.5 seconds and can miss transients; per-worker allocated/reserved
  peaks remain in the receipts.
- Completed work: **32 presentations, 16 temporary Adam steps, eight startup
  forward/backwards, zero generations**. No failed or unknown native work.
- Qualification controller elapsed: **244.462 seconds** (4.07 minutes), versus
  the conservative prelaunch estimate of 15–25 minutes.
- Summed worker elapsed: **310.589 seconds**. This is worker time and double
  counts concurrent occupancy; it must not be reported as physical GPU-card time.
- The independently audited four-worker disk projection remains 614.107GB inside
  the 650GB envelope. Four full 128-response host pools were not qualified by this
  four-response fixture; fresh full-pool admission would still be necessary.

After preserving raw records, compact evidence and independent checks, the four
nonessential disposable tensor files were retired: **25,231,015,936 allocated
bytes**. They are deleted, not archived. Their exact paths, original file hashes,
retirement and loss of direct tensor rereading are recorded in
`qualification/colocation/attempt-001/DISPOSABLE_RETIREMENT.json` on A800. Retained
E4 and the sealed plan permit a future explicit replay. Last checked free disk
was 1,110.767GB, above the unchanged 400GB reserve. No original checkpoint, feedback,
scientific result, environment or required recovery state was deleted.

Raw qualification receipts, samples, logs, sealed inputs and parent-preservation
proof remain under `/data/sources/minhao/Graduate-data/ciod_recipe_search_20261203/qualification/colocation/attempt-001`.
The authenticated compact transfer is retained on Fenrir under
`research/ciod_recipe_search_20261203/colocation_received/`.

## Campaign continuation

The CPU dispatcher alone was held while its E4 worker completed uninterrupted.
After the independent audit and disposable cleanup, the same dispatcher was
resumed, preserving the original clock 1796354842.4341507. It has entered common
canonical-reference establishment; its observer ON/OFF qualification remains
pending. No E4 repetition, main-trial update, algorithm, numerical setting,
configuration, panel or native source change occurred during this check.

The existing one-worker-per-card branch schedule remains in force. No production
phase hooks or two-per-card scheduler were enabled. Each selection probe retains
an otherwise uncontended assigned GPU; final checkpoint sweeps wait for both
cards to be quiet and prohibit transfers. The seven unchanged recipes continue
after their original checks. This report is not a Stage A recipe result.

The main final report must include the separate engineering cost supplement at
`qualification/COLOCATION.json`: add 16 disposable steps/32 presentations and 8
startup forward/backwards separately from trial progress. The planned main 8704
steps plus 128 ordinary observer-control steps and 16 co-location steps total 8848
optimizer applications. Do not confuse the raw comparator status `failed` (speed
admission not met) with an implementation or output failure.
