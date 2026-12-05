# Authorized full CIOD curve

December 5, 2026. GPU0 only. Fresh released DFlash; constant LR 0.00015 from E1 through E58, explicitly confirmed after correcting the exponent. E0 is frozen. E4 has no special role. Keep fixed development prompts, measure each checkpoint, record native serving time, verification calls, accepted draft tokens/call, output tokens, cumulative training responses and optimizer updates. Speedup is total matched-prompt E0 native time divided by event native time. Look for sustained plateau and compare earliest plateau checkpoint with E58 using repeated paired timings.

Other scientific settings inherit the qualified CIOD recipe; no search, DSpark alignment, baseline retraining or Fenrir GPU work.
