# CIOD reference-policy amendment: execution resumed

Status at 2026-12-04T11:19:41.089139+00:00: **running**, not a completed Stage A comparison. Actual execution commit: `d0c39e45a2ef50cbc55ae26a07c5a3340e62edb8`.

The user authorized recording cross-checkpoint token/termination differences without blocking continuation. Native verification, input binding, EOS/cap checks and same-checkpoint repeat consistency remain mandatory. All **210 CIOD CPU tests pass under the actual A800 launcher**. Independent reviews covered evaluation, retained-record reuse, reporting and recovery. Training, serving, feedback, configuration, recipe and launcher implementations are unchanged from the prior live `3f97e8c` source. See `IMPLEMENTATION_AUDIT.json`, `A800_CPU.log` and `PROTOCOL_AMENDMENT.md`.

## Own-state continuation

A0 and A2 are active on physical A800 GPU0 and GPU1 respectively. Remaining recipes are queued. One worker per card, both-card quiet selection probes and final timing remain unchanged.

| Trial | Retained boundary | Next event | Action |
|---|---:|---:|---|
| A0 | E7 | E8 | Resume own complete state |
| A1 | E8 | E9 | Resume own state after safe boundary handover |
| A2 | E9 | E10 | Resume own complete state |
| A3 | E9 | E10 | Resume own complete state |
| A4 | E5 | E6 | Resume own complete state |
| A5 | E8 | E9 | Resume own complete state |
| A6 | shared E4 | E5 | Original not-yet-started recipe fork |

No completed Adam step was repeated. Each resume retains weights, Adam, RNG, predictor/history and input cursor. A1 finished E8 with768 cumulative Adam steps,1536 presentations, cursor1024 and empty accumulation. It was waiting before serving, with no active GPU phase or GPU child, when interrupted. Its preserved KeyboardInterrupt receipt records an operational handover, not a scientific failure. No response or optimizer step was interrupted.

The first resumed **A0 E7 probe completed successfully**:64 valid executions,19 reused records,45 new generations,one recorded reference difference andzero unattempted requests. Each of the five originally stopped probes has19 reusable native-valid records; all95 were independently audited against retained native blocks and engine outputs before sealing. Original failed-reference records remain failed under their original contract. Imported observations retain their source hashes and original timings and do not count as new generations.

## Every original stopped-probe output difference

A0E7, A2E9, A3E9, A4E5 and A5E8 differ on the same request: `opencode:a769e44a33dca68e3ed3663c7598123161d12652972a1cdecfb916d61814f619`. In all five, actual/reference outputs contain792 tokens and terminate at EOS. Their only differences are:

| Zero-based position | E4 reference token ID | Observed token ID |
|---|---:|---:|
| 783 | 311 | 369 |
| 784 | 3705 | 2155 |
| 785 | 2155 | 1946 |

`OUTPUT_DIFFERENCES_AT_RESUME.json` preserves each checkpoint identity, raw-record path/hash and token difference. The retained E7 diagnostic localized that case's target-score change; matching variants in other arms were not independently diagnosed. They remain unclassified output differences with passed native acceptance/commit audits. This is not a claim that every difference is harmless numerical noise or that outputs match an independent target-only reference.

The campaign reporter records later probe, warmup and final differences. Primary full-panel scoring and checkpoint selection remain fixed. A supplementary common exact-canonical subset retains those same checkpoint choices and cannot select another winner. Same-checkpoint final repeats require exact tokens, termination and counts. The checks compare already-planned repetitions and add no generations.

## Storage and retained work

Admission measured949.013GB free, with294.629GB conservative additional writes for34 remaining training events plus overlap, features, history, logs and staging. The400GB reserve is preserved, leaving about254.385GB beyond that reserve at the budgeted peak. No deletion was needed for this continuation.

The original clock is unchanged. All prior job receipts, failed probes, original raw records and startup costs remain. Additional resume startup is separately recorded. No GPU qualification optimizer steps or generations were added for the policy change; the45 fresh A0 probe requests were already unfinished planned work.

The separate E7 diagnosis report remains additional work:four generations,zero Adam across both attempts. It must accompany the eventual Stage A cost audit and must not be counted as main training or final timing. Local launcher-path and stdin-multiprocessing test-invocation issues were resolved by the real A800 module/launcher test run; they did not consume GPU experiment work. The source-staging wrapper's retained CPU lease after SystemExit(0) was released only after its process/group exited, with its original phase evidence preserved.

Final recipe rankings, confidence intervals and all-checkpoint repeat consistency remain pending the planned E12 endpoints and repeated measurements. This report establishes successful continuation under the explicitly amended comparison policy.
