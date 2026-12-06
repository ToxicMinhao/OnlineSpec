# AdaFlash (active head, online initialization) full-curve report

## Material Passport

- Mode: experiment / CPU analysis; no research-stage transition.
- Source: `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/curve.json`; SHA-256 `a5d75549e3d984f84a731786a420ecac2dba1e9be0d192e8cb57c4e44a9db06d`.
- Coverage: E0--E58; raw verification: True.

## Measurement

Fresh AdaFlash (active head, online initialization), constant draft LR 1.5e-4, original alignment; fixed 256-request development panel. Native synchronous generation time excludes checkpoint loading and surrounding trace/IPC/file work. Outer request time is reported separately. Speedup is T0/Tk against the frozen draft, not target-only decoding. Outputs may differ in tokens, length or termination; these are descriptive measurements, not identical-output workload claims.

| Event | Native s | Outer s | Calls | Accepted/call | Output tokens | Training responses | Adam updates | T0/Tk |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 451.145305 | 453.307014 | 18872 | 4.495019 | 103727 | 0 | 0 | 1.000000 |
| 1 | 359.348244 | 361.491119 | 16457 | 5.358510 | 104666 | 128 | 128 | 1.255454 |
| 2 | 369.714055 | 371.759550 | 16344 | 5.403757 | 104685 | 256 | 256 | 1.220255 |
| 3 | 363.763678 | 365.750680 | 16429 | 5.289671 | 103363 | 384 | 384 | 1.240215 |
| 4 | 381.506388 | 383.549530 | 16850 | 5.198398 | 104489 | 512 | 512 | 1.182537 |
| 5 | 358.019839 | 360.083616 | 16123 | 5.464988 | 104264 | 640 | 640 | 1.260113 |
| 6 | 361.233778 | 363.298576 | 16069 | 5.456033 | 103774 | 768 | 768 | 1.248901 |
| 7 | 350.268510 | 352.287929 | 16206 | 5.510798 | 105534 | 896 | 896 | 1.287998 |
| 8 | 360.814002 | 362.851324 | 16182 | 5.407490 | 103718 | 1024 | 1024 | 1.250354 |
| 9 | 352.322646 | 354.343132 | 15930 | 5.568738 | 104670 | 1152 | 1152 | 1.280489 |
| 10 | 367.016219 | 368.965502 | 16276 | 5.373495 | 103773 | 1280 | 1280 | 1.229224 |
| 11 | 360.153273 | 362.123559 | 16088 | 5.378792 | 102666 | 1408 | 1408 | 1.252648 |
| 12 | 359.792104 | 361.780362 | 16117 | 5.451387 | 104016 | 1536 | 1536 | 1.253906 |
| 13 | 363.395550 | 365.418536 | 16121 | 5.452515 | 104055 | 1664 | 1664 | 1.241472 |
| 14 | 360.964023 | 362.932956 | 15934 | 5.522719 | 103963 | 1792 | 1792 | 1.249835 |
| 15 | 359.609464 | 361.665505 | 16162 | 5.548694 | 105882 | 1920 | 1920 | 1.254542 |
| 16 | 362.521373 | 364.558657 | 16159 | 5.565567 | 106130 | 2048 | 2048 | 1.244465 |
| 17 | 355.175513 | 357.210736 | 15914 | 5.599095 | 105045 | 2176 | 2176 | 1.270204 |
| 18 | 346.470071 | 348.451164 | 15620 | 5.625160 | 103519 | 2304 | 2304 | 1.302119 |
| 19 | 348.752250 | 350.722699 | 15849 | 5.547353 | 103808 | 2432 | 2432 | 1.293598 |
| 20 | 355.509259 | 357.498235 | 16169 | 5.573196 | 106323 | 2560 | 2560 | 1.269011 |
| 21 | 358.690978 | 360.734583 | 16064 | 5.519111 | 104763 | 2688 | 2688 | 1.257755 |
| 22 | 353.954774 | 355.902877 | 15834 | 5.512315 | 103147 | 2816 | 2816 | 1.274585 |
| 23 | 349.763670 | 351.812306 | 15718 | 5.714149 | 105550 | 2944 | 2944 | 1.289858 |
| 24 | 354.957435 | 356.860062 | 15902 | 5.514778 | 103643 | 3072 | 3072 | 1.270984 |
| 25 | 357.072752 | 359.095215 | 15874 | 5.544097 | 103919 | 3200 | 3200 | 1.263455 |
| 26 | 352.254169 | 354.333864 | 15697 | 5.624451 | 104010 | 3328 | 3328 | 1.280738 |
| 27 | 348.501606 | 350.478166 | 15952 | 5.579614 | 105004 | 3456 | 3456 | 1.294529 |
| 28 | 358.467839 | 360.432952 | 16019 | 5.644297 | 106465 | 3584 | 3584 | 1.258538 |
| 29 | 350.940320 | 352.984437 | 15819 | 5.547949 | 103624 | 3712 | 3712 | 1.285533 |
| 30 | 348.656054 | 350.716157 | 15727 | 5.809563 | 107121 | 3840 | 3840 | 1.293955 |
| 31 | 340.993312 | 342.916352 | 15326 | 5.762821 | 103672 | 3968 | 3968 | 1.323033 |
| 32 | 352.293060 | 354.356029 | 15787 | 5.639323 | 104848 | 4096 | 4096 | 1.280597 |
| 33 | 342.788159 | 344.768901 | 15665 | 5.630897 | 103907 | 4224 | 4224 | 1.316105 |
| 34 | 353.087374 | 355.075862 | 15737 | 5.657368 | 104811 | 4352 | 4352 | 1.277716 |
| 35 | 341.561242 | 343.586565 | 15728 | 5.691823 | 105291 | 4480 | 4480 | 1.320833 |
| 36 | 355.902727 | 357.891280 | 15940 | 5.601255 | 105275 | 4608 | 4608 | 1.267608 |
| 37 | 349.691353 | 351.686906 | 15785 | 5.555717 | 103533 | 4736 | 4736 | 1.290124 |
| 38 | 350.708892 | 352.783481 | 15764 | 5.556394 | 103406 | 4864 | 4864 | 1.286381 |
| 39 | 347.769448 | 349.815627 | 15558 | 5.715259 | 104516 | 4992 | 4992 | 1.297254 |
| 40 | 339.325253 | 341.357935 | 15288 | 5.808935 | 104120 | 5120 | 5120 | 1.329536 |
| 41 | 341.578522 | 343.590965 | 15454 | 5.765756 | 104594 | 5248 | 5248 | 1.320766 |
| 42 | 343.528780 | 345.480817 | 15659 | 5.811354 | 106701 | 5376 | 5376 | 1.313268 |
| 43 | 339.933949 | 341.943854 | 15432 | 5.672434 | 103007 | 5504 | 5504 | 1.327156 |
| 44 | 344.331582 | 346.395904 | 15391 | 5.775648 | 104316 | 5632 | 5632 | 1.310206 |
| 45 | 338.117074 | 340.019475 | 15512 | 5.728920 | 104407 | 5760 | 5760 | 1.334287 |
| 46 | 335.467100 | 337.390489 | 15391 | 5.675914 | 102778 | 5888 | 5888 | 1.344827 |
| 47 | 341.603694 | 343.513556 | 15579 | 5.725335 | 104816 | 6016 | 6016 | 1.320669 |
| 48 | 343.839929 | 345.931819 | 15711 | 5.660620 | 104689 | 6144 | 6144 | 1.312079 |
| 49 | 345.367906 | 347.361387 | 15783 | 5.644618 | 104910 | 6272 | 6272 | 1.306275 |
| 50 | 357.868437 | 359.797780 | 15924 | 5.602738 | 105200 | 6400 | 6400 | 1.260646 |
| 51 | 345.853815 | 347.817528 | 15408 | 5.748572 | 104017 | 6528 | 6528 | 1.304439 |
| 52 | 338.076721 | 340.021823 | 15290 | 5.851014 | 104784 | 6656 | 6656 | 1.334447 |
| 53 | 356.689546 | 358.633505 | 15966 | 5.608731 | 105552 | 6784 | 6784 | 1.264812 |
| 54 | 341.701013 | 343.668416 | 15460 | 5.754916 | 104462 | 6912 | 6912 | 1.320293 |
| 55 | 352.579980 | 354.616690 | 15795 | 5.573599 | 103879 | 7040 | 7040 | 1.279555 |
| 56 | 342.555553 | 344.544353 | 15593 | 5.626948 | 103366 | 7168 | 7168 | 1.316999 |
| 57 | 347.209187 | 349.160723 | 15810 | 5.634788 | 104951 | 7296 | 7296 | 1.299347 |
| 58 | 356.426939 | 358.404668 | 15610 | 5.799039 | 106162 | 7424 | 7424 | 1.265744 |

## Prespecified sustained plateau

After E58, scan k=1..49. Require max/min of E_k..E_(k+4) ≤1.01. Let m be their median. Every subsequent five-event rolling median, starting k+1..54, must lie in [m/1.01, m×1.01]. Select the earliest qualifying k. This is a descriptive heuristic, not evidence of convergence, and never stops training early.

Selection status: **no_plateau**; event: **None**.

## Final repeated serving

Status: **skipped_no_plateau**.

## Training and operating costs

Times retain their native event boundaries; teacher preparation is nested in feedback preparation. Do not sum overlapping phase timers into wall time.

Detailed event rows are in `event_costs.csv`; source audit paths are retained with every row. These costs are separate from the native development-panel serving curve.

| Recorded component | Sum across completed audited events (s) |
|:---|---:|
| training_seconds | 27537.124131 |
| startup_seconds | 8.095965 |
| publication_seconds | 742.488762 |
| collection_seconds | 11564.721570 |
| feedback_preparation_seconds | 1101.855432 |
| observer_seconds | 1498.274061 |

## Retained checkpoints

All model export locations are listed in `checkpoint_locations.csv`. Retired optimizer/RNG recovery states are deleted, not archived; their retirement receipts describe lost exact-resume capability.

| Event | Export path | Recovery present at report time |
|---:|:---|:---|
| 0 | `/data/sources/minhao/models/qwen3_dflash_foundation_20261022/draft` | False |
| 1 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-001/checkpoint` | False |
| 2 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-002/checkpoint` | False |
| 3 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-003/checkpoint` | False |
| 4 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-004/checkpoint` | False |
| 5 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-005/checkpoint` | False |
| 6 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-006/checkpoint` | False |
| 7 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-007/checkpoint` | False |
| 8 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-008/checkpoint` | False |
| 9 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-009/checkpoint` | False |
| 10 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-010/checkpoint` | False |
| 11 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-011/checkpoint` | False |
| 12 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-012/checkpoint` | False |
| 13 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-013/checkpoint` | False |
| 14 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-014/checkpoint` | False |
| 15 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-015/checkpoint` | False |
| 16 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-016/checkpoint` | False |
| 17 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-017/checkpoint` | False |
| 18 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-018/checkpoint` | False |
| 19 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-019/checkpoint` | False |
| 20 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-020/checkpoint` | False |
| 21 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-021/checkpoint` | False |
| 22 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-022/checkpoint` | False |
| 23 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-023/checkpoint` | False |
| 24 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-024/checkpoint` | False |
| 25 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-025/checkpoint` | False |
| 26 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-026/checkpoint` | False |
| 27 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-027/checkpoint` | False |
| 28 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-028/checkpoint` | False |
| 29 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-029/checkpoint` | False |
| 30 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-030/checkpoint` | False |
| 31 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-031/checkpoint` | False |
| 32 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-032/checkpoint` | False |
| 33 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-033/checkpoint` | False |
| 34 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-034/checkpoint` | False |
| 35 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-035/checkpoint` | False |
| 36 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-036/checkpoint` | False |
| 37 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-037/checkpoint` | False |
| 38 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-038/checkpoint` | False |
| 39 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-039/checkpoint` | False |
| 40 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-040/checkpoint` | False |
| 41 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-041/checkpoint` | False |
| 42 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-042/checkpoint` | False |
| 43 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-043/checkpoint` | False |
| 44 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-044/checkpoint` | False |
| 45 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-045/checkpoint` | False |
| 46 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-046/checkpoint` | False |
| 47 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-047/checkpoint` | False |
| 48 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-048/checkpoint` | False |
| 49 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-049/checkpoint` | False |
| 50 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-050/checkpoint` | False |
| 51 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-051/checkpoint` | False |
| 52 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-052/checkpoint` | False |
| 53 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-053/checkpoint` | False |
| 54 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-054/checkpoint` | False |
| 55 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-055/checkpoint` | False |
| 56 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-056/checkpoint` | False |
| 57 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-057/checkpoint` | True |
| 58 | `/data/sources/minhao/Graduate-data/adaflash_full_curve_20261205/trajectory/20261205T131839715361Z/event-058/checkpoint` | True |

## Limits

One training trajectory and one fixed development panel. Plateau selection uses this same panel; the repeat interval is conditional on the selected checkpoints and does not cover selection or training-seed uncertainty. No extrapolation beyond E58, equivalence claim, algorithm modification, or automatic extension follows from a flat curve. Output-length changes can affect total serving time.
