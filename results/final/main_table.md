# Main table: AUC / pixel IoU, clean and after n JPEG passes (q 60–95, same per-image qualities for all models)

## test_v1 (781 forged + 623 verified authentic)

| model | clean | 1× JPEG | 2× JPEG | 3× JPEG | 95% CI clean | 95% CI 2× JPEG |
|---|---|---|---|---|---|---|
| TruFor zero-shot | 0.694 / 0.334 | not run | not run | not run | [0.674, 0.714] / [0.312, 0.358] | — |
| SegFormer-B2 | 0.997 / 0.934 | 0.914 / 0.395 | 0.883 / 0.290 | 0.874 / 0.229 | [0.995, 0.999] / [0.927, 0.940] | [0.867, 0.900] / [0.265, 0.312] |
| B2 + aug | 0.985 / 0.846 | 0.969 / 0.770 | 0.964 / 0.753 | 0.965 / 0.745 | [0.979, 0.990] / [0.831, 0.861] | [0.955, 0.973] / [0.734, 0.773] |
| B2 + SRM + aug | 0.986 / 0.862 | 0.968 / 0.787 | 0.963 / 0.771 | 0.961 / 0.763 | [0.981, 0.990] / [0.849, 0.873] | [0.955, 0.973] / [0.752, 0.791] |
| Ensemble B2 + B2-aug | 0.994 / 0.907 | 0.970 / 0.767 | 0.964 / 0.749 | 0.964 / 0.740 | [0.991, 0.996] / [0.899, 0.914] | [0.955, 0.973] / [0.730, 0.769] |

## test_v2 (613 forged + 613 verified authentic)

| model | clean | 1× JPEG | 2× JPEG | 3× JPEG | 95% CI clean | 95% CI 2× JPEG |
|---|---|---|---|---|---|---|
| TruFor zero-shot | 0.624 / 0.224 | 0.523 / 0.045 | 0.509 / 0.019 | not run | [0.606, 0.642] / [0.203, 0.247] | [0.501, 0.518] / [0.014, 0.025] |
| SegFormer-B2 | 0.952 / 0.714 | 0.568 / 0.027 | 0.563 / 0.018 | 0.546 / 0.011 | [0.938, 0.963] / [0.688, 0.739] | [0.542, 0.586] / [0.011, 0.026] |
| B2 + aug | 0.813 / 0.417 | 0.711 / 0.237 | 0.698 / 0.212 | 0.693 / 0.204 | [0.792, 0.832] / [0.384, 0.448] | [0.675, 0.720] / [0.187, 0.238] |
| B2 + SRM + aug | 0.795 / 0.464 | 0.708 / 0.281 | 0.692 / 0.258 | 0.693 / 0.249 | [0.774, 0.815] / [0.433, 0.494] | [0.669, 0.714] / [0.228, 0.288] |
| Ensemble B2 + B2-aug | 0.933 / 0.696 | 0.711 / 0.243 | 0.695 / 0.216 | 0.690 / 0.207 | [0.916, 0.945] / [0.670, 0.719] | [0.672, 0.718] / [0.190, 0.242] |

Ensemble = pixel-wise max of the B2 and B2 + aug maps, image score = top-0.1% mean of the max map.
TruFor was not run on test_v1 after JPEG, nor on test_v2 after 3× JPEG.
TruFor is restricted to the same images as our models (test_v1 after the v1.0.1 removals). All numbers are recomputed from the per-image CSVs.

95% CI: paired bootstrap over test documents (1000 resamples, seed 0), AUC / IoU; see bootstrap.md. Test-set noise only: each model was trained once, training-seed variance is not included.
