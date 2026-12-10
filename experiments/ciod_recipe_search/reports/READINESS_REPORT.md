# CIOD Stage A readiness and startup failure

Stage A is incomplete. No recipe result, leaderboard or confidence interval exists yet.

Implementation base: Final_v0 `34c36e9877be07cc6f2314202d812a78275fa635`. First native attempt: `d890dc46624a72e8f4ae2f0e54039360719b6a87`. The implementation/configurations are in OnlineSpec PR1.

The initial54 focused CPU tests and264 inherited tests passed on A800. After the launcher repair, all55 focused tests pass when run through the actual wrapper; an initial test-command mistake invoked the suite outside that wrapper and failed the new PATH-contract test; that failed CPU invocation remains logged. The source seal authenticated51 tracked files and8 configurations. Input preparation passed47,177 checks:7424 adaptation inputs,256dev_select,64dev_probe. Missing staged test configs and a legacy mock missing the new timer field were fixed before native execution; their failed CPU logs remain retained.

## What stopped

SGLang initialization entered its fused-RoPE JIT compiler and failed to locate `ninja` on the launcher's PATH. The existing Ninja binary is `/data/conda_envs/minhao/dflash_tree_qualification_v2/bin/ninja`, beside the existing configured compilers. The scientific environment had no Ninja executable of its own.

The repair adds that existing toolchain directory after the selected scientific environment in PATH. It changes no package, model, optimizer, method, numerical setting or panel. CPU command-resolution checks verify Python3.12.15, Ninja1.13, nvcc and GCC/G++13.4 at the intended paths. The authorized retry reached NVCC and exposed the separate host-compiler binding issue documented below. Finding Ninja alone did not qualify native execution.

The failure occurred before any requested generation or training: zero complete responses, zero feedback packets, zero presentations and zero Adam steps. Runtime initialization did begin; exact internal startup-forward counts are unavailable after the child SIGQUIT. The controller observed termination within39.953915 process-seconds. This is an upper-bound cost, not an exact kernel measurement. The raw worker receipt remained `running` because SIGQUIT prevented its final handler; the separate failure receipt records the observed termination without rewriting the original.

After the first failure both GPUs were idle and storage was1159.099GB. After the second failure both GPUs remained idle with1158.102GB free, preserving the400GBreserve. No old artifacts were deleted. Fenrir Graduate and original A800 studies are unchanged.

## Remaining authorized work

The user approved all seven Stage A trials and repeated measurements after successful checks. The user subsequently authorized automatic retries after a diagnosed repair passes relevant checks. The local ARS workflow now records that decision. Preserve the original clock and failure records, retry only unused parent startup, complete E4 and exact observer qualification, reuse valid A0 E5, run allseven branches throughE12 and final serialtiming. No failed attempt is discarded or hidden.

Planning estimate24–48hours remains provisional and uncalibrated. The parent/A0 measurements will replace it. Native qualification has not passed, and none of A0–A6 has begun training.

Evidence on A800: `/data/sources/minhao/Graduate-data/ciod_recipe_search_20261203/`. See `qualification/STARTUP_FAILURE_001.json`, `qualification/launcher_repair.json`, `jobs/parent/console.log`, original worker/CAMPAIGN receipts and CPU logs. Compact failure and launch-repair receipts accompany this report.

## Second startup failure and checked compiler repair

The retry used `c0b77b92346f0a488e0dac691594fff9038256ce`. Ninja ran, but NVCC tried a bare `gcc` command that does not exist in the selected environment. SGLang's generated CUDA build does not route CC/CXX to NVCC's host compiler. The launcher now sets `NVCC_CCBIN="$CXX"`, retaining the same existing GCC/G++13.4 toolchain. A CPU-only CUDA compilation and shared-library link succeeded in1.147s; no kernel/model was executed. All55 focused CPU tests pass in1.910s through the repaired wrapper. The264 inherited tests had already passed; training and objective code are unchanged by this launcher repair.

The current SGLang JIT cache separately defaults to the login home despite `SGLANG_CACHE_DIR`. Both the storage helper and this launcher now explicitly set `SGLANG_JIT_CACHE_DIR=/data/sources/minhao/.cache/sglang/jit`. The failure records disclose the initial home-cache writes; this is not a claim that the original attempt was fully contained.

An initial CPU compile-check invocation raced the unfinished wrapper transfer and then failed while reading the absent NVCC_CCBIN metadata field. It performed no GPU work. The check was repeated only after the transfer completed; the successful compile/link receipt is retained. The failure is not a scientific result or a qualification pass.

The second native failure also preceded any requested response or training step. Its separately recorded process-occupancy bound is29.924533s; partial runtime-initialization forwards are unknown. The raw worker receipt is preserved alongside the controller's observed termination. Neither failed attempt is erased, and the original campaign clock remains1796354842.4341507. Native qualification still needs to complete.
