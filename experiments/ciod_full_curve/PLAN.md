# Fresh CIOD training curve, E0–E58

## Material Passport

Mode: ARS experiment-agent/run. Status: implementation/preflight; no result yet.
Authority: user request on December 5 and explicit correction of LR to 1.5e-4.
Question: how much additional serving benefit does training beyond a sustained
plateau buy for this fixed OpenCodeInstruct development panel?

## Fixed trajectory

One fresh released DFlash initialization, Qwen3-8B target, seed17, GPU0. Ordinary
qualified CIOD (C+K+PAIR with cumulative COMMON_SCORE) remains unchanged. E1 has
no imported predictor; its completed transition supplies P1 for E2. No E4 fork,
special startup learning rate, optimizer reset, or historical-output equality gate.

Constant LR0.00015, 128 eligible responses/event, two passes, microbatch1,
accumulation2, 512 anchors/response, eight-block head chunks. Native BF16
parameters/probabilities/AdamW, weight decay0.01, clip1, positional decay7,
shuffled responses, Flex attention, training context4096. Final counts:
7,424 eligible responses,14,848 presentations,7,424 AdamW steps. Continue all
58 events even after a plateau; no tuning or automatic extension.

Use the original 7,424 ordered OpenCodeInstruct input requests. Preseal a reserve
of256 previously unselected input-only requests from the same pinned training
reservoir, in ascending source-row order, excluding identities, normalized text,
rendered tokens and all development requests. Consume reserve only if an earlier
response is ineligible (e.g. immediate EOS). Preserve every skipped response and
report actual collection count. Exhaustion preserves the partial pool and stops;
never silently shrink an event. No source answers enter selection or training.

## Serving curve

Reuse the existing256-request CIOD dev_select order. This is a reused development
panel, not fresh confirmation. E0 and every E1–E58 receive one complete sweep.
Use greedy SGLang0.5.18/FA3 BF16, original same-position DFlash alignment,
block16 (15 proposals), output cap2048/EOS, context4096, concurrency1, qualified
graph/cache policy. Capture is disabled during evaluation. GPU0 serves all
measurements; GPU1 stays quiet during timing. No explicit generation warmups.
Engine startup/compilation is recorded separately; any first-request native cost
is retained rather than deleted. Evaluation and collection never train each other.

Primary time is the sum of wall times around native Engine.generate across the
matched prompts. Report outer request time separately. Curve speedup is
T_E0/T_Ek; E0=1.00. Also report calls, accepted draft tokens, pooled accepted/call,
output tokens, termination, cumulative feedback and AdamW updates, and costs.
Output differences across checkpoints or repeats are retained and nonblocking.
Native decoding validity and input/state identity remain required. Each evaluator
invocation has repeats=1; final repeats are separate activations and use actual
mean counts, never an equality stop or assumed identical trajectory.

## Plateau rule fixed before generation

After all59 points exist, scan k=1..49 in increasing order. For the five times
T_k..T_(k+4), require max/min<=1.01. Let m be their median. Require every later
five-event rolling median (starts k+1..54) to remain in [m/1.01,m*1.01]. Select
the earliest qualifying E_k. This demands a stable five-event window plus at
least five later observations, and rejects renewed material gains or sustained
deterioration. It is a descriptive1% operational plateau, not proof of convergence
or equivalence. If no point qualifies, report no sustained plateau; do not force
a favorable checkpoint or extend training.

If selected, seal its identity before new measurement and compare it with E58 in
four paired sweeps with order AB,BA,AB,BA. Rotate prompt order by0/64/128/192
within each pair identically for both checkpoints. Thus each prompt has four
fresh measurements per checkpoint. Preserve every raw output/time; report pooled
calls and summed per-request mean latency. Paired request-bootstrap95% intervals
use10,000 draws,seed20261205. They are conditional on selected fixed checkpoints,
one seed and a reused development panel; no multiple-search correction or
training-seed/general-dataset claim is made. Record E58's extra feedback/updates
and cost separately; serving-only gain is not training-inclusive speedup.

## Work, storage and timing

Core work:7,424 eligible feedback generations (up to256 skip replacements),
7,424 AdamW updates,15,104 curve generations, and at most2,048 paired endpoint
generations. Qualified disposable compiler startup is two forwards/backwards,
zero Adam updates, separately counted. First actual event provides included
recipe/counter/finite checks; there is no duplicate training qualification.

Retain all58 serving exports so selection never requires retraining. Retain the
latest two complete recovery states and all compact results, raw outputs,
predictor rows/bindings, failures and provenance. Retire completed teacher-feature
tensors and superseded recovery files only after the included audit, recording
exact paths, bytes and lost replay/resume capability. No historical study is
deleted by this runner. Budget200GB additional storage with400GB free reserve;
initial audit744.249GB free. Fenrir keeps only code/compact receipts.

Historical A3 measured means:775.311s/event excluding monitoring; ~240s per256
development sweep. Forecast16.42h through the curve plus~0.6h paired remeasurement;
plan20–22h allowing variation. Later input lengths, fresh early low-LR learning
and cumulative predictor fitting can change this estimate. A72h process watchdog
provides an execution safeguard, not permission to tune or add work. Source,
original clock, PID, active phase and all failure/retry costs are retained.
Automatic retry is limited to diagnosed/repaired implementation failures under
the user's standing authorization; no scientific failures are concealed.

## Focused checks

CPU: exact input binding/re-rendering, reserve exclusions, configuration,
E0/E1/E4/E58 observer schedule and supplied-result reuse, count/LR checks,
feature/recovery retirement boundary, nonblocking output differences, plateau
selection edge cases and paired timing/bootstrap accounting. Native checks are
included in E0 and first actual event, using the already qualified unchanged
training/serving source. Preserve completed work if a concrete check fails.

Final deliverables: execution identity, sealed inputs/configuration, all59 curve
rows and plot, per-request/raw records, plateau selection, paired repeat tables
and intervals if applicable, training/collection/predictor/loading/storage costs,
checkpoint locations and final audit. Do not claim a result before completion.
