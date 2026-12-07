# VN1/VN2 LightGBM speed and adaptive research (2026-12-07)

## Speed-only evidence
- LightGBM 4.6.0, Numba 0.65.1, desktop CPU one native thread.
- VN2 origin 132, 20,366 training rows, 599 pairs, 120 rounds; params lr .03, leaves31/depth6/minleaf30/L2=1. Alternating two repeats each; both use keep_training_booster=True. Native median 1.6209079s; compiled median .8873133s, 1.826759x; warm-up/cache load .289089s separately. Native leaf IDs independently verified for every tree on training and inference matrices, identical vector values and predictions. Artifacts D:/ChatGPTResearch/vn1-lgbm-leaf-speed-v3/result.json and vector-predictions.npz; bank SHA256 4fe9a7ce73e14e80dbe4cae413d1866b23217a77c58224559949b46c424b4f20.
- VN1 origin118, 500 series, 12,500 training rows, original fixed40 recipe 7+6 groups. Native repeats .9038589/.9364025s, compiled .5746319/.5658420s including serialization and native reload verification; median speedup 1.613594x, zero prediction difference, cache-load .317334s separately. D:/ChatGPTResearch/vn1-fast-leaf-warm-result.json. First cold integrated call was slower (.891s native vs 1.265s fast), so do not claim universal speedup. CLI --fast-leaf is opt-in; numeric finite ordinary trees only; unsupported splits/features use native fallback. No change to frozen PR47 run.
- Ordinary direct LightGBM shared sequential bin dataset fixture: 1.00536s vs 1.00132s, identical predictions, ~69% less setup but no meaningful end-to-end speedup. Keep native default. D:/ChatGPTResearch/vn1-lgbm-speed-v1-r2/result.json.
- Initial logging script failed due duplicate status keyword, repaired without changing model recipe; no result from failed attempt.

## Adaptive training results (same sampled pilot cohorts, not full original champion)
Desktop job job_76520d30a13a; completed saved results in D:/ChatGPTResearch/vn12-ts-adaptive-20261207/{VN1,VN2}/result.json.
| Metric / scope | Direct fixed40 | Direct tuned | Vector fixed40 | Vector tuned |
|---|---:|---:|---:|---:|
| VN1 500 series, origins131/157, pooled bias-adjusted WAPE | .633579388645 | .635708547743 | .622383310435 | .604260311715 |
| VN2 599 pairs, origins132/144, observed WAPE | .672432866044 | .704421182786 | .655064996300 | .701870913897 |

VN1 tuned vector selected 320 and 280 rounds using inner windows; direct selected 200 and 280. VN2 tuning degraded both fixed40 controls. These reused chronological development cohorts are exploratory, not proof of blind improvement or official VN2 inventory cost. Keep separate pointers. Original full-catalogue PR47 fixed40 replay completed successfully, 11 tests passed, GMM16 original control .459368438907, standard addition .462946529852, vector addition .462673936941 at origin157; retained control. Run 47839291307, artifact 16068947327 SHA256 62ba9d5d7c5c92313ed5a124d864b65ca44331210c8c9ca9c4a6b25927d75f01. No champion promotion.
