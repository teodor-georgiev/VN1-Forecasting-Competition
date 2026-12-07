# VN1 verified research references — 2026-12-07

Keep these evaluation scopes separate. Lower is better for the official VN1 metric: WAPE + absolute aggregate relative bias.

| Scope | Recipe | Score | Status |
|---|---|---:|---|
| Retrospective Phase 2, all 15,053 series x 13 weeks | PR21 persistent-bias corrected ARIMA + AMSI ensemble | 0.4691204554267017 | Verified historical reference; not blind |
| Retrospective Phase 2, same catalogue | PR17 60% learned activity + 30% capped client AutoARIMA + 10% AMSI | 0.4693382738889349 | Frozen original reference |
| Phase 0 historical origin 157 | PR43 hard GMM16 block routing | 0.45907497214 | Best observed of matched hard/soft GMM candidates; NOT selected for promotion |
| Phase 0 pooled calibration | PR43 hard GMM16 block routing | 0.51434295741 | Zero strict CV fold wins; failed fixed gate |
| Phase 0 historical origin 157 | PR44 soft transfer GMM16 block | 0.45957369573 | Rejected; not promoted |

## Evidence

- PR21: https://github.com/teodor-georgiev/VN1-Forecasting-Competition/pull/21
- Phase 2 replay: https://github.com/teodor-georgiev/VN1-Forecasting-Competition/actions/runs/43162687984
- Original frozen champion archive SHA256: 33cdb93ccc2415e9c6697e1074a0e4ecb2ad6066d473480b79a3582aa1122101
- PR43: https://github.com/teodor-georgiev/VN1-Forecasting-Competition/pull/43
- PR43 result comment: https://github.com/teodor-georgiev/VN1-Forecasting-Competition/pull/43#issuecomment-7249930033
- PR43 benchmark: https://github.com/teodor-georgiev/VN1-Forecasting-Competition/actions/runs/46218209834 (completed success; head 2aca1d06801729bf88b5b8afd9ce6b510a7ef001; artifact 15292098631, sha256 4a6eca3672a25ec2812153814fc042dd0ad7ead4a1d695165ff4a474cc547498; artifact expiry 2026-12-13)
- PR44 result: https://github.com/teodor-georgiev/VN1-Forecasting-Competition/pull/44#issuecomment-7250008522
- PR43 research merge commit: d145d73a6f84770626ad3f03f991d0b2ae308a1d

## Promotion and future comparisons

The PR43 code is merged into its existing research parent, not the default branch. The historical 0.45907 is an observed research result, not a Phase 2 score or independent validation champion. Preserve the accepted controls and PR21 reference. Do not select or tune a model on the reused origin 157 or Phase 2. Integrate LightGBM-TS as a separately versioned challenger with matched earlier-origin predictions, exact keys and scoring, and a genuinely independent confirmation window if available. The December demandoAI rerun belongs to a different pipeline and must not overwrite these references.

This document preserves the recorded numeric results and evidence references; it does not contain model binaries or a new training result.
