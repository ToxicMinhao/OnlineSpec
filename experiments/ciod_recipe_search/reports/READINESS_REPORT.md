# CIOD Stage A readiness and startup failure

Stage A is incomplete. No recipe result, leaderboard or confidence interval exists yet.

Implementation base: Final_v0 `34c36e9877be07cc6f2314202d812a78275fa635`. First native attempt: `d890dc46624a72e8f4ae2f0e54039360719b6a87`. The implementation/configurations are in OnlineSpec PR1.

The initial54 focused CPU tests and264 inherited tests passed on A800. After the launcher repair, all55 focused tests pass when run through the actual wrapper; an initial test-command mistake invoked the suite outside that wrapper and failed the new PATH-contract test; that failed CPU invocation remains logged. The source seal authenticated51 tracked files and8 configurations. Input preparation passed47,177 checks:7424 adaptation inputs,256dev_select,64dev_probe. Missing staged test configs and a legacy mock missing the new timer field were fixed before native execution; their failed CPU logs remain retained.

## What stopped

SGLang initialization entered its fused-RoPE JIT compiler and failed to locate `ninja` on the launcher's PATH. The existing Ninja binary is `/data/conda_envs/minhao/dflash_tree_qualification_v2/bin/ninja`, beside the existing configured compilers. The scientific environment had no Ninja executable of its own.

The repair adds that existing toolchain directory after the selected scientific environment in PATH. It changes no package, model, optimizer, method, numerical setting or panel. CPU command-resolution checks verify Python3.12.15, Ninja1.13, nvcc and GCC/G++13.4 at the intended paths. Native startup has not yet been retried; finding the binary is not proof that subsequent compilation or GPU qualification passes.

The failure occurred before any requested generation or training: zero complete responses, zero feedback packets, zero presentations and zero Adam steps. Runtime initialization did begin; exact internal startup-forward counts are unavailable after the child SIGQUIT. The controller observed termination within39.953915 process-seconds. This is an upper-bound cost, not an exact kernel measurement. The raw worker receipt remained `running` because SIGQUIT prevented its final handler; the separate failure receipt records the observed termination without rewriting the original.

Both GPUs are idle. Free storage after failure:1159.099GB, preserving the400GBreserve. No old artifacts were deleted. Fenrir Graduate and original A800 studies are unchanged.

## Remaining authorized work

The user approved all seven Stage A trials and repeated measurements after successful checks. The invoked ARS workflow separately requires a decision before retrying a crashed native attempt; that specific retry is pending. Once authorized, preserve the original clock and failure records, retry only unused parent startup, complete E4 and exact observer qualification, reuse valid A0 E5, run allseven branches throughE12 and final serialtiming. No failed attempt is discarded or hidden.

Planning estimate24–48hours remains provisional and uncalibrated. The parent/A0 measurements will replace it. Native qualification has not passed, and none of A0–A6 has begun training.

Evidence on A800: `/data/sources/minhao/Graduate-data/ciod_recipe_search_20261203/`. See `qualification/STARTUP_FAILURE_001.json`, `qualification/launcher_repair.json`, `jobs/parent/console.log`, original worker/CAMPAIGN receipts and CPU logs. Compact failure and launch-repair receipts accompany this report.
