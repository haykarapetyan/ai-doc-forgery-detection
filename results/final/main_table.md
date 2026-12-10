# Main table: AUC / pixel IoU, clean and after n JPEG passes (q 60–95, same per-image qualities for all models)

## test_v1 (781 forged + 623 verified authentic)

| model | clean | 1× JPEG | 2× JPEG | 3× JPEG |
|---|---|---|---|---|
| TruFor zero-shot | 0.694 / 0.334 | not run | not run | not run |
| SegFormer-B2 | 0.997 / 0.934 | 0.914 / 0.395 | 0.883 / 0.290 | 0.874 / 0.229 |
| B2 + aug | 0.985 / 0.846 | 0.969 / 0.770 | 0.964 / 0.753 | 0.965 / 0.745 |
| B2 + SRM + aug | 0.986 / 0.862 | 0.968 / 0.787 | 0.963 / 0.771 | 0.961 / 0.763 |
| Ensemble B2 + B2-aug | 0.994 / 0.907 | 0.970 / 0.767 | 0.964 / 0.749 | 0.964 / 0.740 |

## test_v2 (613 forged + 613 verified authentic)

| model | clean | 1× JPEG | 2× JPEG | 3× JPEG |
|---|---|---|---|---|
| TruFor zero-shot | 0.624 / 0.224 | 0.523 / 0.045 | 0.509 / 0.019 | not run |
| SegFormer-B2 | 0.952 / 0.714 | 0.568 / 0.027 | 0.563 / 0.018 | 0.546 / 0.011 |
| B2 + aug | 0.813 / 0.417 | 0.711 / 0.237 | 0.698 / 0.212 | 0.693 / 0.204 |
| B2 + SRM + aug | 0.795 / 0.464 | 0.708 / 0.281 | 0.692 / 0.258 | 0.693 / 0.249 |
| Ensemble B2 + B2-aug | 0.933 / 0.696 | 0.711 / 0.243 | 0.695 / 0.216 | 0.690 / 0.207 |

Ensemble = pixel-wise max of the B2 and B2 + aug maps, image score = top-0.1% mean of the max map.
TruFor was not run on test_v1 after JPEG, nor on test_v2 after 3× JPEG.
TruFor is restricted to the same images as our models (test_v1 after the v1.0.1 removals). All numbers are recomputed from the per-image CSVs.
