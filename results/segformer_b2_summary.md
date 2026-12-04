# SegFormer-B2 — test results

Config: `configs/segformer_b2.yaml`. Checkpoint: best by val auc+iou. Negatives: verified pairs (`authentic`), v1.0.1 removals applied.

| set | images | AUC | AP | pixel F1 | pixel IoU |
|---|---|---|---|---|---|
| test_v1 | 781 + 623 | 0.997 | 0.998 | 0.962 | 0.934 |
| test_v2 | 613 + 613 | 0.952 | 0.967 | 0.770 | 0.714 |
| test_v2 after 2× JPEG | 613 + 613 | 0.563 | 0.585 | 0.024 | 0.018 |

By source (image AUC / pixel IoU):

| source | v1 AUC | v1 IoU | v2 AUC | v2 IoU | v2 2×JPEG AUC | v2 2×JPEG IoU |
|---|---|---|---|---|---|---|
| cord | 1.000 | 0.924 | 1.000 | 0.907 | 0.557 | 0.024 |
| xfund | 0.978 | 0.884 | 0.968 | 0.820 | 0.525 | 0.005 |
| sroie | 1.000 | 0.968 | 0.972 | 0.710 | 0.635 | 0.023 |
| wildreceipt | 1.000 | 0.936 | 0.919 | 0.538 | 0.564 | 0.016 |
| png_sources (cord+xfund) | 0.991 | 0.913 | 0.989 | 0.882 | 0.545 | 0.018 |

Training (val = full images, sliding window):

| epoch | train loss | val AUC | val AP | val IoU | best |
|---|---|---|---|---|---|
| 0 | 0.7994 | 0.973 | 0.980 | 0.747 | ✓ |
| 1 | 0.1365 | 0.995 | 0.997 | 0.850 | ✓ |
| 2 | 0.0773 | 0.996 | 0.996 | 0.867 | ✓ |
| 3 | 0.0594 | 0.996 | 0.997 | 0.914 | ✓ |
| 4 | 0.0436 | 0.998 | 0.998 | 0.928 | ✓ |
| 5 | 0.0354 | 0.998 | 0.998 | 0.936 | ✓ |
| 6 | 0.0323 | 0.997 | 0.998 | 0.936 |  |
| 7 | 0.0304 | 0.996 | 0.998 | 0.943 | ✓ |
| 8 | 0.0278 | 0.996 | 0.998 | 0.944 | ✓ |
| 9 | 0.0255 | 0.996 | 0.998 | 0.944 | ✓ |
