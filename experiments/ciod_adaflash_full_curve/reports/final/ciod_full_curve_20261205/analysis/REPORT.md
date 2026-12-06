# CIOD full-curve report

## Material Passport

- Mode: experiment / CPU analysis; no research-stage transition.
- Source: `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/curve.json`; SHA-256 `0d20681d915ebb324aefcf722972fc010ed49b34cd2c0af94f684cf6e361006c`.
- Coverage: E0--E58; raw verification: True.

## Measurement

Fresh CIOD, constant draft LR 1.5e-4, original alignment; fixed 256-request development panel. Native synchronous generation time excludes checkpoint loading and surrounding trace/IPC/file work. Outer request time is reported separately. Speedup is T0/Tk against the frozen draft, not target-only decoding. Outputs may differ in tokens, length or termination; these are descriptive measurements, not identical-output workload claims.

| Event | Native s | Outer s | Calls | Accepted/call | Output tokens | Training responses | Adam updates | T0/Tk |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 257.950340 | 260.170719 | 16334 | 5.458124 | 105504 | 0 | 0 | 1.000000 |
| 1 | 250.691405 | 252.748557 | 15817 | 5.668964 | 105504 | 128 | 128 | 1.028956 |
| 2 | 247.752210 | 249.821928 | 15604 | 5.739618 | 105184 | 256 | 256 | 1.041163 |
| 3 | 245.785223 | 247.863666 | 15465 | 5.800517 | 105183 | 384 | 384 | 1.049495 |
| 4 | 245.004912 | 247.121029 | 15448 | 5.821854 | 105403 | 512 | 512 | 1.052837 |
| 5 | 243.481336 | 245.591083 | 15386 | 5.834915 | 105183 | 640 | 640 | 1.059426 |
| 6 | 242.708552 | 244.753381 | 15291 | 5.877444 | 105183 | 768 | 768 | 1.062799 |
| 7 | 241.960445 | 244.041938 | 15262 | 5.890643 | 105183 | 896 | 896 | 1.066085 |
| 8 | 241.828159 | 243.877734 | 15228 | 5.906357 | 105183 | 1024 | 1024 | 1.066668 |
| 9 | 240.069937 | 242.212542 | 15108 | 5.960683 | 105183 | 1152 | 1152 | 1.074480 |
| 10 | 238.448794 | 240.466596 | 15051 | 5.987177 | 105183 | 1280 | 1280 | 1.081785 |
| 11 | 238.437905 | 240.429851 | 15031 | 5.996674 | 105183 | 1408 | 1408 | 1.081834 |
| 12 | 237.433019 | 239.448313 | 14994 | 6.014472 | 105183 | 1536 | 1536 | 1.086413 |
| 13 | 237.786120 | 239.817516 | 14993 | 6.035817 | 105504 | 1664 | 1664 | 1.084800 |
| 14 | 237.550136 | 239.587131 | 14965 | 6.049382 | 105504 | 1792 | 1792 | 1.085877 |
| 15 | 237.049245 | 239.503371 | 14954 | 6.054367 | 105504 | 1920 | 1920 | 1.088172 |
| 16 | 236.439253 | 238.832372 | 14914 | 6.073421 | 105504 | 2048 | 2048 | 1.090979 |
| 17 | 236.259537 | 238.310086 | 14879 | 6.089925 | 105504 | 2176 | 2176 | 1.091809 |
| 18 | 235.751420 | 237.762938 | 14866 | 6.096260 | 105504 | 2304 | 2304 | 1.094162 |
| 19 | 235.428938 | 237.427163 | 14818 | 6.119382 | 105504 | 2432 | 2432 | 1.095661 |
| 20 | 233.924321 | 235.972848 | 14742 | 6.134174 | 105183 | 2560 | 2560 | 1.102709 |
| 21 | 233.839838 | 236.296544 | 14711 | 6.171164 | 105504 | 2688 | 2688 | 1.103107 |
| 22 | 234.562735 | 236.568874 | 14772 | 6.141484 | 105504 | 2816 | 2816 | 1.099707 |
| 23 | 234.365583 | 236.711714 | 14770 | 6.142451 | 105504 | 2944 | 2944 | 1.100632 |
| 24 | 234.413178 | 236.403824 | 14758 | 6.148259 | 105504 | 3072 | 3072 | 1.100409 |
| 25 | 233.352167 | 235.317727 | 14705 | 6.173750 | 105504 | 3200 | 3200 | 1.105412 |
| 26 | 232.805753 | 235.258584 | 14683 | 6.184703 | 105504 | 3328 | 3328 | 1.108007 |
| 27 | 233.048718 | 235.077047 | 14706 | 6.173467 | 105504 | 3456 | 3456 | 1.106852 |
| 28 | 231.579974 | 233.578271 | 14615 | 6.218474 | 105504 | 3584 | 3584 | 1.113872 |
| 29 | 232.216759 | 234.241088 | 14645 | 6.203073 | 105504 | 3712 | 3712 | 1.110817 |
| 30 | 232.763024 | 234.799223 | 14640 | 6.205806 | 105504 | 3840 | 3840 | 1.108210 |
| 31 | 231.621293 | 233.579930 | 14615 | 6.217927 | 105504 | 3968 | 3968 | 1.113673 |
| 32 | 231.882133 | 233.917805 | 14625 | 6.213060 | 105504 | 4096 | 4096 | 1.112420 |
| 33 | 230.991984 | 232.993528 | 14551 | 6.249605 | 105504 | 4224 | 4224 | 1.116707 |
| 34 | 230.060369 | 232.038842 | 14507 | 6.271386 | 105504 | 4352 | 4352 | 1.121229 |
| 35 | 230.235026 | 232.225677 | 14529 | 6.260651 | 105504 | 4480 | 4480 | 1.120378 |
| 36 | 231.074496 | 233.107413 | 14569 | 6.240648 | 105504 | 4608 | 4608 | 1.116308 |
| 37 | 230.025112 | 231.977346 | 14494 | 6.255830 | 105183 | 4736 | 4736 | 1.121401 |
| 38 | 230.045870 | 232.006429 | 14495 | 6.277613 | 105504 | 4864 | 4864 | 1.121300 |
| 39 | 229.230327 | 231.256872 | 14444 | 6.281016 | 105183 | 4992 | 4992 | 1.125289 |
| 40 | 229.520806 | 231.517836 | 14459 | 6.273740 | 105183 | 5120 | 5120 | 1.123865 |
| 41 | 228.749627 | 230.673002 | 14438 | 6.283904 | 105183 | 5248 | 5248 | 1.127654 |
| 42 | 229.297963 | 231.262179 | 14451 | 6.277559 | 105183 | 5376 | 5376 | 1.124957 |
| 43 | 229.803265 | 231.809394 | 14458 | 6.274381 | 105183 | 5504 | 5504 | 1.122483 |
| 44 | 229.634349 | 231.592029 | 14458 | 6.274173 | 105183 | 5632 | 5632 | 1.123309 |
| 45 | 228.548733 | 230.500658 | 14398 | 6.304487 | 105183 | 5760 | 5760 | 1.128645 |
| 46 | 229.157905 | 231.078928 | 14442 | 6.282509 | 105183 | 5888 | 5888 | 1.125645 |
| 47 | 229.250849 | 231.236972 | 14421 | 6.315304 | 105504 | 6016 | 6016 | 1.125188 |
| 48 | 228.112874 | 230.117821 | 14382 | 6.312822 | 105183 | 6144 | 6144 | 1.130801 |
| 49 | 228.156035 | 230.112979 | 14361 | 6.323376 | 105183 | 6272 | 6272 | 1.130587 |
| 50 | 227.253026 | 229.276065 | 14305 | 6.351765 | 105183 | 6400 | 6400 | 1.135080 |
| 51 | 227.278813 | 229.216045 | 14327 | 6.340406 | 105183 | 6528 | 6528 | 1.134951 |
| 52 | 227.862587 | 229.818379 | 14315 | 6.346699 | 105183 | 6656 | 6656 | 1.132043 |
| 53 | 227.869267 | 229.859548 | 14374 | 6.339015 | 105504 | 6784 | 6784 | 1.132010 |
| 54 | 227.098272 | 229.050179 | 14326 | 6.341058 | 105183 | 6912 | 6912 | 1.135853 |
| 55 | 227.785821 | 229.720368 | 14370 | 6.340919 | 105504 | 7040 | 7040 | 1.132425 |
| 56 | 227.608444 | 229.532947 | 14321 | 6.365966 | 105504 | 7168 | 7168 | 1.133307 |
| 57 | 227.181749 | 229.141540 | 14317 | 6.368094 | 105504 | 7296 | 7296 | 1.135436 |
| 58 | 227.497262 | 229.544646 | 14337 | 6.358025 | 105504 | 7424 | 7424 | 1.133861 |

## Prespecified sustained plateau

After E58, scan k=1..49. Require max/min of E_k..E_(k+4) ≤1.01. Let m be their median. Every subsequent five-event rolling median, starting k+1..54, must lie in [m/1.01, m×1.01]. Select the earliest qualifying k. This is a descriptive heuristic, not evidence of convergence, and never stops training early.

Selection status: **selected**; event: **37**.

## Final repeated serving

Status: **completed**.

A is the selected plateau checkpoint; B is E58. Four pairs run AB, BA, AB, BA, with all 256 requests per activation and actual request/count means across repeats. Loading and activation costs remain separate from native serving time.

E58 native time reduction versus plateau: **1.0023%**, paired 95% request-bootstrap interval **[0.2452, 1.6736]%** (10000 draws, seed 20261205).
Paired outputs with differing tokens: 4/1024; within-checkpoint requests with varying repeat outputs: 0/512.

| Pair | Checkpoint | Native s | Outer request s | Loading s | Activation s |
|---:|:---|---:|---:|---:|---:|
| 1 | A | 230.385323 | 232.427310 | 29.177373 | 768.928998 |
| 1 | B | 227.781012 | 229.699559 | 25.368747 | 842.097432 |
| 2 | B | 227.629634 | 229.582448 | 25.481652 | 767.579142 |
| 2 | A | 229.786280 | 231.820757 | 24.877327 | 882.523341 |
| 3 | A | 230.441919 | 232.423229 | 25.510371 | 797.864854 |
| 3 | B | 228.070359 | 230.114646 | 25.286096 | 847.545282 |
| 4 | B | 227.948928 | 229.949184 | 25.461725 | 781.014873 |
| 4 | A | 230.044358 | 232.066307 | 25.083983 | 825.252518 |

## Training and operating costs

Times retain their native event boundaries; teacher preparation is nested in feedback preparation. Do not sum overlapping phase timers into wall time.

Detailed event rows are in `event_costs.csv`; source audit paths are retained with every row. These costs are separate from the native development-panel serving curve.

| Recorded component | Sum across completed audited events (s) |
|:---|---:|
| collection_seconds | 7709.001188 |
| feedback_preparation_seconds | 1081.237384 |
| teacher_preparation_seconds_nested | 1056.468380 |
| training_seconds | 32565.666978 |
| predictor_before_seconds | 726.341844 |
| predictor_after_seconds | 622.708295 |
| predictor_fit_seconds | 18.394671 |
| training_activation_seconds | 135.876712 |
| publication_and_offload_seconds | 1090.373643 |
| serving_loading_seconds | 1488.996379 |
| serving_shutdown_seconds | 25.538019 |

## Retained checkpoints

All model export locations are listed in `checkpoint_locations.csv`. Retired optimizer/RNG recovery states are deleted, not archived; their retirement receipts describe lost exact-resume capability.

| Event | Export path | Recovery present at report time |
|---:|:---|:---|
| 0 | `/data/sources/minhao/models/qwen3_dflash_foundation_20261022/draft` | False |
| 1 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-001/checkpoint` | False |
| 2 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-002/checkpoint` | False |
| 3 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-003/checkpoint` | False |
| 4 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-004/checkpoint` | False |
| 5 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-005/checkpoint` | False |
| 6 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-006/checkpoint` | False |
| 7 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-007/checkpoint` | False |
| 8 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-008/checkpoint` | False |
| 9 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-009/checkpoint` | False |
| 10 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T071150611766Z/event-010/checkpoint` | False |
| 11 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-011/checkpoint` | False |
| 12 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-012/checkpoint` | False |
| 13 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-013/checkpoint` | False |
| 14 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-014/checkpoint` | False |
| 15 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-015/checkpoint` | False |
| 16 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-016/checkpoint` | False |
| 17 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-017/checkpoint` | False |
| 18 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-018/checkpoint` | False |
| 19 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-019/checkpoint` | False |
| 20 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-020/checkpoint` | False |
| 21 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-021/checkpoint` | False |
| 22 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-022/checkpoint` | False |
| 23 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-023/checkpoint` | False |
| 24 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-024/checkpoint` | False |
| 25 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-025/checkpoint` | False |
| 26 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-026/checkpoint` | False |
| 27 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-027/checkpoint` | False |
| 28 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-028/checkpoint` | False |
| 29 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-029/checkpoint` | False |
| 30 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-030/checkpoint` | False |
| 31 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-031/checkpoint` | False |
| 32 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-032/checkpoint` | False |
| 33 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-033/checkpoint` | False |
| 34 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-034/checkpoint` | False |
| 35 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-035/checkpoint` | False |
| 36 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-036/checkpoint` | False |
| 37 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-037/checkpoint` | False |
| 38 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-038/checkpoint` | False |
| 39 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-039/checkpoint` | False |
| 40 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-040/checkpoint` | False |
| 41 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-041/checkpoint` | False |
| 42 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-042/checkpoint` | False |
| 43 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-043/checkpoint` | False |
| 44 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-044/checkpoint` | False |
| 45 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-045/checkpoint` | False |
| 46 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-046/checkpoint` | False |
| 47 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-047/checkpoint` | False |
| 48 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-048/checkpoint` | False |
| 49 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-049/checkpoint` | False |
| 50 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-050/checkpoint` | False |
| 51 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-051/checkpoint` | False |
| 52 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-052/checkpoint` | False |
| 53 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-053/checkpoint` | False |
| 54 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-054/checkpoint` | False |
| 55 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-055/checkpoint` | False |
| 56 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-056/checkpoint` | False |
| 57 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-057/checkpoint` | True |
| 58 | `/data/sources/minhao/Graduate-data/ciod_full_curve_20261205/trajectory/20261205T131844483134Z/event-058/checkpoint` | True |

## Limits

One training trajectory and one fixed development panel. Plateau selection uses this same panel; the repeat interval is conditional on the selected checkpoints and does not cover selection or training-seed uncertainty. No extrapolation beyond E58, equivalence claim, algorithm modification, or automatic extension follows from a flat curve. Output-length changes can affect total serving time.
