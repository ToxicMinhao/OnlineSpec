# Complete-event co-location qualification

User-authorized scheduling check; all scientific settings remain fixed. The
acceptance metric is complete paired-worker wall time, with no separate
training-only speed gate. The earlier four-response test remains historical.

Four isolated copies restore the complete shared E4 state. Each executes the
ordinary A0 E5 path: collect128 eligible responses from the same sealed next
inputs, train256 presentations/128 Adam steps, perform the before/after predictor
readouts and cumulative fit, persist a complete state, and evaluate64 fixed
requests. No additional E4 probe or generation warmup is introduced. Ineligible
feedback attempts remain visible and are charged separately.

Run two copies serially and then two concurrently on the same physical A800.
Both modes use the identical optional phase-coordination path. The serial
complete pair is timed before any CPU correctness audit. The concurrent pair
is timed from before launch until both workers exit, including all lease waits.
Fixed run order and one pair per mode limit precision; this is a scheduling
admission measurement, not a publication-grade speedup estimate.

Engine startup and checkpoint selection hold an exclusive campaign-wide lease.
After its probe, an atomic downgrade lets that same engine collect alongside
another training worker. Training holds a shared slot through readouts, fitting,
CPU offload and publication. Final evaluation is exclusive and does not
downgrade. No process is suspended while holding CUDA work. Failures retain
their lease until the owning process group is confirmed stopped.

## Gates and accounting

- Exact draft/Adam/RNG/history/presentation/anchor/loss equality, verified
  session-ID normalization only; compare the serial path to retained ordinary
  observer-ON E5 before starting concurrent work.
- Exact collected tokens, termination, traces and prepared feature tensors;
  exact final evaluation outputs and counts.
- At least8GiB sampled free GPU memory and32GB available host memory; initial
  two-worker admission122GB available host memory.
- Allow100GB temporary disk growth while keeping400GB free reserve. Audit and
  retire the disposable copies before adding production branch overlap.
- Admit higher density only if complete concurrent-pair time is lower and all
  correctness/resource checks pass. Four-worker production admission is a
  separate live resource check, not inferred solely from the two-worker test.

Budget:512 eligible feedback responses,1024 training presentations,512 temporary
Adam steps,8 startup forwards/backwards,512 predictor response-level forwards,
and256 evaluation generations. Expected total768 generations when all collected
feedback is eligible. Actual chunks/recomputation and ineligible attempts come
from native receipts. Each pair has a two-hour execution bound; expected entire
check and audit60–90minutes after implementation. Preserve the original main
campaign clock and all previous qualification costs.

Normal checkpoints are compared directly on A800. No duplicate tensor snapshot
or bulk tensor transfer to Fenrir is needed. Preserve compact evidence before
retiring only these disposable state/features. They never replace A0 or E4.
