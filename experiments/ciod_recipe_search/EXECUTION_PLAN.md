# CIOD Stage A execution plan

Base: OnlineSpec Final_v0 `34c36e9877be07cc6f2314202d812a78275fa635`.
The execution commit is recorded in every native job receipt. ARS experiment/run supervision uses same-team delegated source reviews, not a blinded external audit.

Seven fixed recipes resume one newly built complete E4 state. The method, tokenizer/model pins, BF16/Flex/FA3 arithmetic, block16, output2048/EOS, context4096 and optimizer settings other than LR stay unchanged. Frozen imported predictors are disabled; cumulative causal fitting uses64 responses/64 anchors/seed20261130. Training seed17, accumulation2,512-anchor cap and eight-block projection chunks remain fixed.

## Work and order

Create E4 once:512 eligible responses,1024 presentations,512 Adam steps. The seven E5–E12 branches add7168 eligible feedback responses,16384 presentations and8192 steps. All E12 endpoints have1536 cumulative eligible responses. Actual skipped inputs and request cursor are recorded.

Qualification runs observer-on and ordinary observer-free resume serially from E4 on physical GPU0. It compares exact scientific state and normalizes only authenticated session IDs and timing/path metadata. The ON run really probes E4 before training. Its E5 becomes A0, so only OFF adds256 presentations/128 steps. Startup forwards/backwards have zero Adam steps and are accounted from native receipts. The controller never blindly retries. The user authorizes the executor to diagnose, repair, check and retry the smallest remaining work automatically, retaining the original clock, all failure evidence and costs; scientific settings and limits cannot change under this authorization.

Normal probes:64 requests at E4 and each trial E5–E12, one repeat. Common256 canonical outputs are established from E4 once and reconciled against the parent's original64 references. Every other execution uses those exact tokens/termination. Canonical establishment, initial parent evaluation, OFF final evaluation and the extra qualification E4 probe are charged separately.

After A0 qualification, use one independent process per A800; schedule the four-pass arms early. Final timing starts only after all native training jobs close and both GPUs are quiet. All candidate measurements use physical GPU0. Candidate order is forward, reverse, half-rotation over three repeats. Each checkpoint/repeat gets two fixed warmups (first two dev_select requests), excluded from scoring. The separately sealed historical warmup inputs are preserved as source inventory and are not executed by this rule.

Eight to fifteen candidates: sharedE4, everyE12, and each trial's best E5–E11 point only if its coarse native time beats E12. Scored final budget6144–11520, plus48–90 fixed warmups. No extra recipes, thresholds or automatic later stage.

## Resources and monitoring

Source and native artifacts stay below /data/sources/minhao; existing environment /data/conda_envs/minhao/dflash_specforge_20261022. The launch wrapper sources the A800 environment helper and pins four OMP/MKL/OpenBLAS threads. Model/runtime packages are not modified.

Initial measured free space1,159.595GB; reserve400GB. Conservative peak additional allocation650GB includes all checkpoint/recovery boundaries, two active feature pools, raw results and temporary publication overlap. Completed branch feature tensors may be retired only after ledger-first verification of their committed state and compact evidence; retained checkpoints, canonical outputs, traces, observation histories, source and failures are never retired by this controller. Parent and qualification payloads remain protected. Retired features are not archived and cannot later be replayed byte-for-byte.

The controller checks disk/process state every10s, refuses new jobs below reserve+20GB, records all process costs, and declares a48-hour per-job hard timeout to stop hung jobs. It never alters scientific settings or silently retries a failed native attempt. Independent successful branches continue after an isolated branch failure. Timed evaluation has no concurrent training or transfers.

Planning estimate24–48hours is provisional; use parent/A0 native phase costs to revise it. It is not extrapolated from an older two-GPU implementation. Measured wall/card time, initialization, collection, preparation, training, predictor readout/fitting, publication, probes and final measurements remain separate.

## Checks and reports

CPU checks cover strict ordinary resume, narrow recipefork, LR override afterAdam load, complete pass counts, observer/RNG/reference isolation, native timer boundaries, source/panel selection, scheduler and reporting. Inherited test fixtures are staged separately; their generator gains only the new timer field. Missing fixture files and that fixture adaptation remain recorded as CPU preparation failures, with zero native work.

Report summed paired native API timing with10000 request bootstrap draws(seed20261203), per-request/repeat data, calls/acceptance and both matchedE12 and best-measured leaderboards. Development selection remains conditional on this parent/seed and tested range. Confidence intervals do not remove selection optimism or measure training-seed robustness. No mechanism superiority or equivalence is assumed.
