# CIOD training-recipe search — Codex execution handoff

## 1. Objective and execution scope

Find a strong CIOD learning-rate/pass-count configuration on Code development data while keeping the completed CIOD mechanism fixed. Implement the small amount of experiment tooling needed, run the seven short trials below, measure their serving performance, publish the results, and stop at the report.

Proceed from implementation through execution after the focused checks in Section 8 pass. Do not stop after writing the search code to request another approval.

This handoff authorizes **Stage A only**:

1. Prepare the fixed Code input stream and development panels.
2. Create or reuse the specified calibrated E4 parent.
3. Fork seven trials and train each for eight additional events.
4. Measure event-level development curves and confirm candidate checkpoints with repeated timing.
5. Return the two leaderboards and a recommendation for the next longer confirmation.

The immediate result is the best short-horizon continuation recipe found within this screen. Feedback-window comparisons, full E58 runs, other datasets, and the five-method main comparison are subsequent stages.

## 2. Repository and fixed method

Repository: <https://github.com/ToxicMinhao/OnlineSpec>

Start from **`Final_v0`**, reviewed at `34c36e9877be07cc6f2314202d812a78275fa635`. The reviewed default `main` contains the older TAIL implementation. Record the actual implementation commit used for this experiment.

Use the existing A800 environment, model paths, and working machine configuration. Keep the Qwen3-8B target and released DFlash block-16 drafter, greedy decoding, concurrency one, BF16 training/serving, and the existing attention implementations. Retain the established context and output limits, including context 4,096 and maximum 2,048 new tokens where these are the current working configuration. Keep machine-specific memory settings from the working native setup.

Keep these parts of CIOD fixed:

- Current matching-prefix-plus-first-error direct-loss support.
- C preservation, K+ support construction, PAIR repair objective, and COMMON_SCORE allocation across HIGH and LOW patterns.
- All objective constants, positional decay, anchor limits, optimizer settings other than learning rate, gradient clipping, and precision.
- The existing twelve-feature predictor, its labels, fitting objective and optimizer, initial feature scaling, cumulative completed-transition history, and event-boundary installation of predictor updates.

Explicitly activate cumulative ADAPT. The default continuation mode is still `tail`.

```toml
[objective]
continuation = "adapt"
# Retain the other required objective fields from the working configuration.

[predictor_training]
responses = 64
anchors = 64
seed = 20261130
```

An imported predictor without `predictor_training` is a fixed-predictor run. That is not the requested method.

For fresh Final_v0 initialization, leave the imported predictor unset. The first event uses the existing C+K+PAIR bootstrap, then a successful fit from that completed transition becomes available for the next event. Keep this causal lifecycle. Do not replace it with development-label fitting or a predictor fitted on future events.

## 3. Data and shared E4 parent

### Fixed input manifests

Use the established OpenCodeInstruct preparation and prompt format. Prepare:

| Manifest | Size | Use |
|---|---:|---|
| Adaptation stream | Enough for 1,536 eligible feedback responses, plus skipped-input allowance | E4 startup plus eight additional events |
| `dev_select` | 256 requests | Repeated checkpoint timing and selection |
| `dev_probe` | Fixed 64-request subset of `dev_select` | Cheap event-level monitoring |

Both development panels must be disjoint from adaptation data. Keep the future paper evaluation set separate from this search. Resolve duplicate/source identities through the existing data preparation, and save the chosen IDs and order.

Use one shared canonical output-reference set for `dev_select`, with the corresponding subset for `dev_probe`. Reuse compatible existing references or establish missing ones once from the common parent. Every checkpoint must be compared against these same token outputs and termination conditions, rather than establishing its own reference. These are native speculative-verifier references, not an independent target-only AR measurement.

The runtime consumes prepared JSON arrays with `record_id`, `prompt`, and `role` (`feedback` or `evaluation`), rather than raw dataset tables. Reuse the established single-user-message rendering and thinking setting.

Prepare the full intended adaptation input manifest before creating the parent. Recovery stores the rendered input stream, so appending a different stream later is not an ordinary resume operation. If the existing 7,424-response campaign stream is available, prepare that complete stream now while executing only the Stage A prefix.

Count **eligible feedback responses used for training** separately from raw input records consumed. Record skipped requests and the input cursor. Every trial must use the same ordered continuation inputs and the same eligibility rule; check the actual trained IDs at matched checkpoints.

### Fixed parent

Use a parent after **four completed events**, called E4:

| Parent setting | Value |
|---|---:|
| Responses per event | 128 |
| Passes per event | 2 |
| Learning rate | 3e-4 |
| Microbatch size | 1 |
| Gradient accumulation | 2 |
| Completed eligible feedback responses | 512 |
| Completed optimizer updates | 512 |

The parent must contain the drafter, Adam state, RNG state, input position, and complete cumulative predictor history. Confirm that a fitted predictor is available before branching. E4 is chosen in advance, not selected by development performance.

Reuse an existing compatible Final_v0 E4 parent if it satisfies this specification and has the required input manifests and predictor history. Otherwise create it once. Report the actual startup lifecycle and successful predictor fits.

A PR #75 predictor JSON alone is not a replacement for its historical training state. Do not treat a fresh refactor parent as numerically identical to that older campaign.

## 4. Seven trials and exact accounting

All trials start from the same E4 parent. Each processes the next **1,024 eligible feedback responses**, giving **eight additional events** at window 128. E12 means twelve events completed in total.

Keep microbatch size one, accumulation two, and the constant learning-rate schedule. **Omit `max_optimizer_steps_per_event`** in these trials so that the configured pass count actually executes.

| Trial | Passes/event | Learning rate | New updates/event | New updates over 8 events | Total updates at E12 |
|---|---:|---:|---:|---:|---:|
| A0 — incumbent | 2 | 3e-4 | 128 | 1,024 | 1,536 |
| A1 | 1 | 3e-4 | 64 | 512 | 1,024 |
| A2 | 4 | 3e-4 | 256 | 2,048 | 2,560 |
| A3 | 2 | 1.5e-4 | 128 | 1,024 | 1,536 |
| A4 | 2 | 6e-4 | 128 | 1,024 | 1,536 |
| A5 | 4 | 1.5e-4 | 256 | 2,048 | 2,560 |
| A6 | 1 | 6e-4 | 64 | 512 | 1,024 |

Every E12 endpoint has seen **1,536 total eligible feedback responses**, including startup. The seven branches require **8,192 new optimizer updates** in total; creating the E4 parent adds 512. Report monitoring checks and evaluation costs separately.

The general complete-window count here is:

`updates = eligible_responses × passes / accumulation_steps`

Keep startup and branch updates separate when pass counts differ. The same product of learning rate and passes does not make two AdamW trajectories equivalent.

`online.events` is a **total cumulative target**. An E4 fork requires `online.events = 12` for eight new events. Setting it to eight would run only four new events.

Each branch collects its own causal model feedback and maintains its own predictor history after E4. Do not share later fitted predictors or observed transition labels between branches. Ordinary event checkpoints should be retained through E12 so that timing can revisit an earlier peak.

## 5. Minimal experiment-layer implementation

Keep orchestration in an experiment module or directory, for example `experiments/ciod_recipe_search/`. Add narrow hooks to the runtime where needed. Search metadata and probe schedules should stay outside the scientific training configuration.

### A. Explicit recipe fork

Ordinary `--resume` currently permits changes only to the total event target, output destination, and resume pointer. It rejects changed learning rate and pass count. Implement a separate, explicit experiment-fork operation for this screen.

The fork must:

1. Restore the same parent drafter, Adam moments and counters, RNG state, input cursor, and complete predictor history.
2. Apply the trial's learning rate and pass count, with its own output directory and total event target.
3. **Set the requested optimizer learning rate after `optimizer.load_state_dict`.** Loading Adam state otherwise restores the parent's parameter-group learning rate.
4. Log the effective optimizer learning rate and actual completed presentation/update counts.
5. Save ordinary compatible checkpoints, so subsequent same-recipe continuation uses the normal runner.

Preserve ordinary exact-resume behavior. A deliberate changed-recipe fork should not be implemented by silently accepting any configuration mismatch.

Keep `config.models.draft` as the original released-drafter initializer. Keep `config.objective.predictor` as the original predictor initializer, usually unset. Restore the parent's current fitted predictor through predictor history, rather than rewriting it as a new initialization. The workflow checks that the recovered history's initial predictor matches the configuration.

### B. Optional event observer

The current workflow evaluates initial and final checkpoints. Add an optional observer to obtain the intermediate points without repeatedly starting another serving engine.

Use the serving engine already loaded at the start of the next collection phase to evaluate the previous event's published checkpoint. Measure E4 once and E5–E12 for every trial. Reuse a valid existing final evaluation for E12 rather than duplicating it.

The observer should:

- Run `dev_probe` with `capture=False` and preserve training RNG using the existing helper.
- Create no feedback packets, predictor observations, calibration rows, or optimizer updates.
- Leave input progress, response sampling, anchor sampling, and cumulative predictor history unchanged.
- Pass the matching subset of canonical references when evaluating a subset. The evaluator checks the exact reference-ID set.
- Be optional and disabled by default in ordinary operation.

Use `dev_probe` with one repeat for the training configuration's normal evaluation panel. Use a standalone evaluation configuration for the larger finalist panel, without mutating the training configuration saved in recovery.

### C. Separate native generation time

Retain the existing request timer, but add `native_generation_seconds` immediately around the synchronous native `engine.generate` call. The current outer timer also includes trace RPCs, JSON writes, and trace reads.

Store both times. Rank serving candidates using the native generation measurement with identical timing boundaries. Describe it as elapsed native generation API time, not GPU-kernel-only time or an independently demonstrated instrumentation-free deployment latency.

Do not time model loading, checkpoint loading, predictor fitting, or development-report writing as generation. Record those costs separately.

## 6. Measurements and checkpoint selection

### Event probes

For E4 and each completed E5–E12 checkpoint, record:

- Trial, completed event, new/total eligible feedback responses, and new/total optimizer updates.
- Requested and effective learning rate, passes, and actual presentations.
- Native generation time and outer request time for each probe request.
- Generated tokens, accepted draft tokens, verification calls, and the existing acceptance metric with its counting convention.
- Predictor fit success, cumulative observation counts, and existing training diagnostics.

Keep existing presentation/pass logs. Separate one-pass and two-pass trials are needed to compare complete online trajectories; a pass-one snapshot from a two-pass trajectory cannot replace the one-pass arm.

Use fixed warmup rules and request ordering. One-repeat 64-request probes identify promising regions and trajectory shape; they are not precise evidence for tiny latency differences.

### Repeated checkpoint timing

After all seven branches reach E12:

1. Evaluate the shared E4 parent and every trial's E12 checkpoint on `dev_select`, with **three timing repeats**.
2. For each trial, identify its best earlier checkpoint from the E5–E11 coarse native-latency curve. If that point beats its coarse E12 measurement, also evaluate it on `dev_select` with three repeats.
3. Reuse measurements of identical checkpoints. This requires at most fifteen candidate checkpoints, including the shared E4 parent.
4. Run these measurements serially on the same physical A800, without concurrent training on that device. Use identical warmup and balance candidate order across repeats.

For each request, average repeats before aggregating. Use summed matched request times for the primary comparison:

`relative_speedup = sum(A0_request_time) / sum(candidate_request_time)`

`latency_reduction_percent = 100 × (1 − sum(candidate_request_time) / sum(A0_request_time))`

Higher relative speedup and positive latency reduction are better. This is **speedup versus CIOD A0**, not the future target-only AR speedup.

Return paired 95% bootstrap intervals by resampling request identities, retaining the matched method timings. Use 10,000 draws with one recorded seed. These intervals describe request/timing uncertainty for the selected checkpoints; they do not estimate variation across independent training seeds.

Produce two views:

| View | Comparison | Purpose |
|---|---|---|
| Matched endpoint | Every E12 candidate versus A0 E12 | LR/pass comparison at equal new-feedback exposure |
| Best measured checkpoint | Best repeatedly measured point for each recipe versus A0's best repeatedly measured point | Joint recipe and early stopping comparison within this screen |

Include E4 as the common option to stop before any branch updates. If it outperforms the trained continuations, state that result rather than forcing selection of a later checkpoint.

Describe the second view as development selection among measured checkpoints. It is not an unbiased final-test result or proof that every possible stopping point was exhaustively measured.

Use serving latency for ranking. Verification calls and acceptance explain a result but do not replace the latency measurement. Keep tied or uncertain contenders in the recommendation; do not add a new numerical acceptance threshold or new mechanism parameters to force a winner.

## 7. Execution order and resource use

1. Implement explicit forks, optional event probes, and the native generation timer.
2. Prepare the manifests and E4 parent.
3. Complete the focused checks below. Reuse valid work from these checks in A0 where possible.
4. Run A0 and A1–A6 to E12. Start with A0 to establish runtime and memory use.
5. Run repeated checkpoint timing, create tables/curves, and write the report.

The runtime alternates serving and training and offloads training state between phases. If independent A800 devices are available and native memory use permits it, one trial per device may run concurrently. Keep trials isolated by process and output directory. Final timing still uses one consistent physical device and an uncontended measurement window.

Do not infer the refactor's duration from the earlier two-GPU campaign. Report actual GPU time and wall time. If an individual trial fails, preserve its failure reason and continue independent valid trials when possible. Do not silently change that arm's LR, precision, pass count, or method to rescue it.

## 8. Focused checks before the full screen

These checks address experiment correctness directly; a large new audit framework is unnecessary.

### Fork behavior

Check that a same-recipe fork reproduces ordinary resume, that a changed-LR fork really uses the requested optimizer LR, and that P1/P2/P4 produce 64/128/256 updates per complete event. Verify restored predictor-history counts and input position.

### Observer on/off comparison

Run one native event twice from the same E4 parent with the same recipe and inputs: once with the development observer enabled and once disabled. Run serially on the same device.

Compare trained request IDs and tokens, response/anchor sampling, presentation/update counters, final drafter and Adam state, predictor observations and fitted state, and training RNG state. Paths, timestamps, trace-file numbering, and extra evaluation output are not expected to match.

Start with an exact comparison. If the ordinary native stack itself varies across identical runs, compare against an unmonitored repeat before attributing that variation to the observer. Keep the established precision and kernels. Report the observed level of agreement rather than asserting exact neutrality without evidence.

Reuse the valid monitored E5 checkpoint as A0's first event if compatible. Only the off branch needs to be extra training work.

### Data separation and ordinary execution

Check that probe IDs do not enter feedback or predictor-fitting rows. Load a resulting checkpoint through the ordinary runner/evaluator with the search controller and observer absent. Perform final serving measurement with event probes disabled.

## 9. What remains after search

The search controller, trial scheduling, leaderboards, and optional development observer are experiment tooling. They can be excluded from normal execution after selection. Keep their code and reports for reproducibility.

The selected LR, passes, window, startup policy, stopping point, and trained checkpoint remain. CIOD's own predictor readouts, cumulative fitting, and event-boundary updates also remain; those are part of the algorithm, not the removable search layer.

Monitoring adds elapsed work and can affect serving warmup, so do not describe the entire search run's wall time as ordinary unmonitored deployment cost. Use the separate final timing to measure the chosen checkpoint.

A winner from E4 is a continuation recipe conditional on the fixed startup. It can run without the controller, but applying only its later LR/pass values from the released draft creates a different training trajectory. A later confirmation must use the normal entry point and the explicitly declared startup policy before treating the recipe as established for the final main experiment.

## 10. Required return and stopping point

Return a concise `REPORT.md` plus machine-readable tables and usable configs/checkpoint locations:

- Which recipe/checkpoint leads, its measured advantage over A0, and its uncertainty.
- Matched-E12 and best-measured-checkpoint leaderboards, including LR, passes, event, feedback exposure, updates, native latency, outer latency, calls, and acceptance.
- Event curves against both total eligible feedback responses and total optimizer updates.
- Per-request and per-repeat timing tables, the fixed split/ID manifests, and exact generated trial TOMLs.
- Shared-parent initialization, predictor fitting/history summary, and the observer-on/off result.
- Actual feedback, training, predictor-fitting, probe, and final-timing costs, with failed trials identified.
- Recommendation for up to two challengers to continue alongside A0 in the next longer stage, including a slower-improving contender if the curves justify it.

Publish the implementation and report through the project's normal PR workflow. Stop after the Stage A report. Do not automatically launch window sweeps, longer training, other datasets, or baseline arms.

The report should answer: **Which LR/pass choices are worth carrying forward, does earlier stopping help within the measured horizon, and can the selected run execute without depending on the search controller?**

## Source map for implementation

Paths below refer to the reviewed Final_v0 revision:

- [Configuration and ADAPT activation](https://github.com/ToxicMinhao/OnlineSpec/blob/34c36e9877be07cc6f2314202d812a78275fa635/src/graduate/config/settings.py)
- [Checkpoint recovery and resume restrictions](https://github.com/ToxicMinhao/OnlineSpec/blob/34c36e9877be07cc6f2314202d812a78275fa635/src/graduate/training/checkpoint.py)
- [Online workflow and predictor lifecycle](https://github.com/ToxicMinhao/OnlineSpec/blob/34c36e9877be07cc6f2314202d812a78275fa635/src/graduate/online/workflow.py)
- [Evaluation and reference identities](https://github.com/ToxicMinhao/OnlineSpec/blob/34c36e9877be07cc6f2314202d812a78275fa635/src/graduate/online/evaluation.py)
- [Native generation wrapper and timing location](https://github.com/ToxicMinhao/OnlineSpec/blob/34c36e9877be07cc6f2314202d812a78275fa635/src/graduate/serving/engine.py)
- [Trainer and event accounting](https://github.com/ToxicMinhao/OnlineSpec/blob/34c36e9877be07cc6f2314202d812a78275fa635/src/graduate/training/trainer.py)
- [Cumulative predictor state and fitting](https://github.com/ToxicMinhao/OnlineSpec/blob/34c36e9877be07cc6f2314202d812a78275fa635/src/graduate/training/predictor.py)

The planning review inspected source and exercised configuration/CLI checks. Native A800 execution and the observer/fork checks above remain the executor's work.
