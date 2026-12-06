# CIOD resumption and aligned AdaFlash full curves

## Material Passport

ARS experiment-agent/run. User authorized both runs on December5, after the qualified CIOD completion repair. This is execution within the existing research stage. No algorithm or hyperparameter search is added.

## Exact scope

CIOD resumes its complete E10 draft/Adam/RNG/predictor state on physical GPU0. Keep its original campaign clock and all failed evidence. Reuse the27 valid E10 evaluation records; perform the remaining229 inputs, including the failed28th request. Then collect/train E11–E58 normally. No completed training is repeated. The original E0 outputs remain descriptive comparisons, never output-equality gates. Startup is the qualified two disposable forwards/backwards and zero Adam steps.

AdaFlash starts on physical GPU1 from released DFlash and a fresh seed17 online-trained length head. It is NOT a resume of the two-response qualification. Use the same ordered OpenCodeInstruct stream/reserve and fixed256 development inputs. Train E1–E58:128eligible responses/event, two passes, microbatch1/accumulation2,512anchors, constant draftLR1.5e-4, BF16 AdamW/weightdecay0.01/clip1, positionaldecay7, Flex training, training/context4096. Preserve qualified repo loss/clipping and detached length-head MSE, headLR2e-4 and threshold1.3. The head stays enabled and physically shortens verification2–16; draft computation remains16. Greedy FA3,2048tokens/EOS,concurrency1, existing graph/cache policy. Head online learning is enabled from E1; its random E0 is explicitly disclosed rather than called author-pretrained parity.

Each method uses its own current draft to collect feedback; matched inputs do not imply identical response tokens or training pools. Algorithm-specific differences are CIOD's allocation predictor/loss versus AdaFlash loss/head. All shared settings stay fixed.

## Measurements and coordination

Measure the same256dev prompts at own E0 and every event. Record native Engine.generate time, outer request time, verification calls, accepted draft tokens/call, output tokens/termination, cumulative eligible feedback, presentations and Adam steps. E0time/currenttime is each method's own serving speedup, not target-only acceleration. AdaFlash E0 includes its untrained head and differs from CIOD's fixed-width E0. Cross-GPU absolute comparisons remain labeled by physical card; do not assert a contemporaneous paired cross-method latency confidence interval from these curves.

Use shared OS leases for collection/training and exclusive leases for timed serving. Waiting occurs before phase execution, after GPU synchronization/offload; never pause kernels or adjust measured times. After evaluation, downgrade the lease for collection. Record admission wait, GPU identities/processes and idle registered parent contexts. Validate resource observations before committing curve points. No uncoordinated training or artifact transfer is admitted during measurement.

After all59points, independently apply the existing sustained1% plateau rule to each curve (five-event window and all later rolling medians; earliest qualifying E1–E49). Preserve the complete E58 run even if plateau/null/harm occurs. If a plateau exists, remeasure that checkpoint and E58 on its assigned GPU using AB/BA/AB/BA and the same0/64/128/192prompt rotations; four repeats/checkpoint,2048generations. Otherwise report no sustained plateau and skip extra timing. Reuse the existing10,000draw paired request bootstrap/seed20261205. No new settings/arms/events.

## Storage and accounting

Keep400GB free reserve. Before launch retire only six reviewed, superseded Stage-A A6 E5–E10 optimizer recovery files, approximately25.286GB, after complete compact metadata/export/evidence checks and no-open-reader checks. Preserve all Stage-A model exports and E11/E12recoveries. Exact old optimizer/RNG continuation is lost, not archived; record paths/hashes/free-space change.

Conservative additional peak320.569GB includes all48remainingCIODexports,58Ada draft/head exports, latest recoveries, two maximum4096token128response teacher pools, two simultaneous pending recovery files,25GBevidence and4GBcache/staging. Admission rounds to322GB additional, plus400GBreserve. Completed feature pools and older recoveries retire only after authenticated completed-event audits; retain all serving exports and newesttwo complete recovery states. No selected historical checkpoints are deleted.

Each complete trajectory has7424eligible feedback responses,14848presentations and7424Adamsteps. CIOD has1280steps already complete; remaining6144. Ada has7424newsteps. Each full curve has15104generations, plus up to2048remeasurement and256feedback replacements. CIOD's originalfailedgeneration and76-second/3generation/0Adam diagnostic remain separate. No duplicate qualification learning. Own startup/CPUaudit/loading/coordination/publication/training/head/predictor costs remain separate from serving.

Forecast from observedCIOD10events: about14–18hours remaining without coordination; Ada approximately16–22hours standalone, uncertain because head-controlled response lengths affect work. Plan roughly24–30hours for both full curves and repeated sweeps under exclusive measurement windows; revise from actualfirstfullAdaevent. CIOD's72hour watchdog remains on its original clock; Ada gets72hours from its own launch. These are execution bounds, not permission to tune or extend58events.

## Sources and outputs

OriginalCIODsource and failedstate remain intact. Isolated `source/` keeps original f76d4b3 numerical source plus completion repair, partial-evaluation resume and experiment coordination. Separate `ada_source/` retains the qualified currentAda implementation plus passive orchestration hooks; Graduate itself gets no experiment logic. Seal everyexecutionfile and config/input/checkpoint identity beforelaunch. Outputs remain under the originalCIOD root and `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205`. A shared run-local control root owns plan, retirement, preparation, source identities and logs. Return livePIDs/phase/estimate after startup; final curve/report/audit follow completion.
