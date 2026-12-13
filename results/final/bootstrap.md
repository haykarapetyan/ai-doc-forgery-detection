# Paired bootstrap over documents: 95% intervals

1000 resamples of the test **documents** (not images) with replacement, seed 0; test_v1: 772 documents, test_v2: 611. Every image of a drawn document enters with that document's multiplicity, so a forgery and its verified negative stay together. The same resamples are used for all models and JPEG levels (paired). Interval = 2.5 / 97.5 percentiles; point = full test set. JPEG: 2 passes, q 60–95, the same per-image qualities for all models.

**Only test-set noise is covered.** Each model was trained once (one seed): the spread over training seeds was not estimated and can be of the same order or larger, especially after JPEG.

## test_v1: AUC and pixel IoU, 95% CI

| model | AUC clean | AUC 2× JPEG | IoU clean | IoU 2× JPEG |
|---|---|---|---|---|
| TruFor zero-shot | 0.694 [0.674, 0.714] | not run | 0.334 [0.312, 0.358] | not run |
| A = SegFormer-B2 | 0.997 [0.995, 0.999] | 0.883 [0.867, 0.900] | 0.934 [0.927, 0.940] | 0.290 [0.265, 0.312] |
| B = B2 + aug | 0.985 [0.979, 0.990] | 0.964 [0.955, 0.973] | 0.846 [0.831, 0.861] | 0.753 [0.734, 0.773] |
| B2 + SRM + aug | 0.986 [0.981, 0.990] | 0.963 [0.955, 0.973] | 0.862 [0.849, 0.873] | 0.771 [0.752, 0.791] |
| ensemble (max of A and B maps) | 0.994 [0.991, 0.996] | 0.964 [0.955, 0.973] | 0.907 [0.899, 0.914] | 0.749 [0.730, 0.769] |

## test_v2: AUC and pixel IoU, 95% CI

| model | AUC clean | AUC 2× JPEG | IoU clean | IoU 2× JPEG |
|---|---|---|---|---|
| TruFor zero-shot | 0.624 [0.606, 0.642] | 0.509 [0.501, 0.518] | 0.224 [0.203, 0.247] | 0.019 [0.014, 0.025] |
| A = SegFormer-B2 | 0.952 [0.938, 0.963] | 0.563 [0.542, 0.586] | 0.714 [0.688, 0.739] | 0.018 [0.011, 0.026] |
| B = B2 + aug | 0.813 [0.792, 0.832] | 0.698 [0.675, 0.720] | 0.417 [0.384, 0.448] | 0.212 [0.187, 0.238] |
| B2 + SRM + aug | 0.795 [0.774, 0.815] | 0.692 [0.669, 0.714] | 0.464 [0.433, 0.494] | 0.258 [0.228, 0.288] |
| ensemble (max of A and B maps) | 0.933 [0.916, 0.945] | 0.695 [0.672, 0.718] | 0.696 [0.670, 0.719] | 0.216 [0.190, 0.242] |

## Differences (paired), 95% CI

x − y; `P(≤0)` = share of resamples where x is not better than y (one-sided bootstrap p-value).

| set | JPEG | difference | ΔAUC [95% CI] | P(ΔAUC≤0) | ΔIoU [95% CI] | P(ΔIoU≤0) |
|---|---|---|---|---|---|---|
| test_v1 | clean | B − TruFor | 0.291 [0.271, 0.312] | 0.000 | 0.512 [0.488, 0.536] | 0.000 |
| test_v1 | clean | ensemble − B | 0.009 [0.005, 0.015] | 0.000 | 0.061 [0.050, 0.072] | 0.000 |
| test_v1 | clean | A − B | 0.013 [0.008, 0.018] | 0.000 | 0.088 [0.077, 0.101] | 0.000 |
| test_v1 | 2× | ensemble − B | -0.000 [-0.002, 0.001] (CI contains 0) | 0.700 | -0.004 [-0.007, -0.002] | 1.000 |
| test_v1 | 2× | A − B | -0.081 [-0.098, -0.065] | 1.000 | -0.463 [-0.487, -0.438] | 1.000 |
| test_v2 | clean | B − TruFor | 0.189 [0.159, 0.217] | 0.000 | 0.193 [0.150, 0.237] | 0.000 |
| test_v2 | clean | ensemble − B | 0.120 [0.103, 0.137] | 0.000 | 0.279 [0.252, 0.303] | 0.000 |
| test_v2 | clean | A − B | 0.139 [0.121, 0.158] | 0.000 | 0.297 [0.270, 0.321] | 0.000 |
| test_v2 | 2× | B − TruFor | 0.189 [0.164, 0.213] | 0.000 | 0.193 [0.167, 0.219] | 0.000 |
| test_v2 | 2× | ensemble − B | -0.003 [-0.009, 0.003] (CI contains 0) | 0.854 | 0.004 [0.000, 0.009] | 0.011 |
| test_v2 | 2× | A − B | -0.134 [-0.163, -0.105] | 1.000 | -0.194 [-0.219, -0.167] | 1.000 |

B − TruFor on test_v1 exists only for clean images: TruFor was not run on test_v1 after JPEG.

