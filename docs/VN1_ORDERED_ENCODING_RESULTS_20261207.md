# VN1 categorical encoding ablations — 2026-12-07
Historical development only, 500 sampled series (seed42), full 15,053 catalogue for causal context, outer origins118/144, inner105/131, fixed40 rounds, pooled WAPE+absolute relative bias.
| Recipe | Direct | Grouped-vector |
|---|---:|---:|
| Numeric baseline | .543494710182685 | .5406148119834017 |
| Inner-selected native/hierarchy | .5748267172401763 | .5733715921373501 |
| Inner-selected WoE/ordered TE/native | .5660306102874741 | .5743930885447074 |
Ordered encoders use only matured 13-week labels, two horizon blocks, smoothing20, global prior, six groupings; synthetic manual calculation and future-perturbation tests passed. Earlier category baseline reused exact source, ordered keys, feature/label bank and predictions. Both outer folds reject the selected encoder on the exact score. No promotion.
Job job_35bd34d59688 succeeded in 55.34s; result D:/ChatGPTResearch/vn1-ordered-encoding-v1/result.json and fold prediction/model artifacts. Source data SHA256 3e5a6170630c3d0c30258fd48a18d3ea12c2e7aa7e9c5e5bd08c1418e5b0d5d2; ordered key SHA256 2e6c4e9f33fa94e53a595f4cd56aa7d88c5ec2ca06f5c77f0d845d94e8fb16aa. Original category result D:/ChatGPTResearch/vn1-category-screen-v1/result.json. Retain numeric baseline. The existing original full VN1 champion remains separate.
