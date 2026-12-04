# Implementation review before native execution

Execution source: `860e9873d1e056b6b78caecd863006f5b51bc5d7`.

The runner calls the existing SGLang DFlash generator and evaluator. No production
source, training objective, optimizer, inference kernel, checkpoint, or CIOD
measurement policy is changed. This separate scope permits the intentional
simultaneous evaluation that the completed CIOD campaign excluded.

Two independent team review roles inspected the protocol and runner. Review found
and repaired two timing-coordination issues before GPU work: background startup
now finishes before foreground startup/warmup, avoiding a busy-only foreground
cooldown; background stopping now requires an actual native call ending after
foreground completion, avoiding a false coverage failure in a normal file-write
gap. The fixed cap remains 128 background workload requests per busy block.

A simulated complete controller run also caught a marker/process-exit race:
`END.json` can appear between a marker check and a process-exit check. The repaired
loop checks the marker again before rejecting a successful process exit, while
still rejecting any failed peer. All 18 focused CPU tests pass on Fenrir and A800;
an independent reviewer reran them. These are shared-team reviews, not blinded
external replication.

The native engine uses a free NCCL port and unique IPC paths/instance identity;
concurrent engines require no port or numerical override. Physical device UUIDs,
source files and input artifacts are sealed before generation. All six files in
the two draft exports are hashed before/after the test. Target configuration and
EOS policy are also bound. Raw outputs survive validation failures. The native
trace validator, token/EOS/count comparisons and process ownership checks remain
hard gates. New GPU processes outside this runner's groups stop its work without
signalling the unknown process.

Both the original native-API timer and the observed API intervals are retained.
The observer's outer time includes its pre-call record write; the ordinary
evaluator's outer time additionally includes observer validation/persistence.
These are explicitly instrumented outer latencies, not instrumentation-free
production request latency. GPU1 uses the same native generator and validators,
with one-request evaluator invocations; its actual duty/overlap is reported.

Staging-only failures: A800 lacks rsync, so transfer used scp. One archive
extraction started before upload completion and failed with EOF. After scp exit
zero, only extraction was repeated; complete source hashes and all A800 CPU tests
passed before launch. Neither staging failure executed a generation or Adam step.
Raw staging notes remain in the local study record. Native outcomes remain to be
measured; passing CPU tests is not a latency or output-parity result.
