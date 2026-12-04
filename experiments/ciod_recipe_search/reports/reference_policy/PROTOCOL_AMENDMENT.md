# CIOD Stage A: output-agreement amendment and own-state continuation

The user authorized this change on December 4, 2026 after the retained E7 diagnosis. Cross-checkpoint differences from the immutable shared E4 canonical outputs are now nonblocking measurements. Native decoding, models, precision, kernels, seven recipes, data order, panels, seeds, optimizer settings, checkpoint-selection rule and three final timing repeats remain unchanged.

## Checks and interpretation

- `reference_policy="record"` is an explicit experiment option. Other callers retain the default `"exact"`. This is not a saved scientific-configuration change.
- Input identity, prompt bindings, native acceptance/commit/coverage, EOS/output-cap and finite-training checks remain mandatory. No native verifier implementation changes.
- Repeated executions of the same checkpoint must agree on exact tokens, termination and verification counts. Final repeats run in separate processes; reporting reloads actual raw token sequences and binds them to the sealed checkpoint. Warmup tokens/termination must match the same checkpoint's scored execution; warmup counts are recorded.
- The original failed comparisons remain failures under the former contract. They are not erased or retroactively marked passed. Their native-valid rows may be reused under the new contract with original provenance, timing and a separate reused/new counter.
- Output differences are labelled unclassified unless separate evidence establishes their cause. The E7 diagnostic explains that particular target-score change; it does not prove every future difference harmless or numerical.

## Recovery and work accounting

The prior CPU dispatcher is retired independently of its worker process groups. Existing workers finish without interruption. The new controller requires the old controller/groups to be gone, phase leases empty and both GPUs quiet before takeover.

Each stopped trial restores its own latest complete recovery, including weights, Adam state, predictor/history, RNG and input cursor. It does not repeat completed Adam updates. A never-started recipe forks the original qualified E4 parent. New job names and output directories preserve every previous receipt and failure. Complete existing E12 runs may be reused.

A sealed partial-probe map names retained raw records explicitly. Before reuse, the execution preflight audits native acceptance/positions/commits and seals raw/native/engine records plus checkpoint/config/reference identities. The evaluator revalidates the bound panel prefix, EOS/cap, trace/counts and timings. Only remaining requests are generated. Imported timings retain their original execution cost; fresh invocation startup and elapsed costs stay separate. Reused serving operations do not advance training RNG.

The original campaign clock is preserved byte-for-byte. Cost accounting includes every old/new attempt and separately retained qualification supplements. The continuation requires all seven E12 endpoints and one completed probe per trial at E5–E12 before final candidate selection. It keeps one worker per card and exclusive selection probes/final timing across both cards.

## Required final outputs

The full fixed panel remains the primary comparison and determines checkpoint selection. `REFERENCE_DIFFERENCES.csv` includes per-token differences, lengths, termination, checkpoint/attempt and raw evidence paths across probes, warmups and final measurements. `REFERENCE_SUMMARY.csv` provides denominators and scope summaries.

`EXACT_CANONICAL_SUBSET.json` and `EXACT_CANONICAL_SENSITIVITY.csv` use one common exact-canonical subset across all valid measured candidates, retaining the original full-panel checkpoint choices. No subset-based winner reselection is allowed. An empty subset has no estimate. Missing or invalid candidate evidence remains explicit.

Different generated outputs can change the workload. Full-panel speed is therefore native serving performance under the declared runtime, not a proof of identical-output speedup or independent target-only losslessness. The common-subset comparison exposes sensitivity to that distinction; it does not replace the primary panel.
