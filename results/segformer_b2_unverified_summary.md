# SegFormer-B2, unverified negatives (ablation) — test results

Config `configs/segformer_b2_unverified.yaml`: backbone nvidia/mit-b2, SRM branch off, degradation augmentations off, train negatives `authentic_unverified`, val negatives `authentic_unverified`. 10 epochs, seed 42. Best checkpoint by val auc+iou = epoch 9 (val AUC 0.995, IoU 0.948). Test negatives: verified pairs (`authentic`) unless the set name says otherwise. JPEG passes: q 60–95 with a per-image seed, the same for every model.

| set | images | AUC | AP | pixel F1 | pixel IoU |
|---|---|---|---|---|---|
| test_v1 clean | 781 + 623 | 0.998 | 0.998 | 0.963 | 0.937 |
| test_v2 clean | 613 + 613 | 0.959 | 0.971 | 0.762 | 0.708 |
| test_v2 2× JPEG | 613 + 613 | 0.548 | 0.578 | 0.027 | 0.021 |
| test_v1, official negatives | 781 + 812 | 0.998 | 0.999 | 0.963 | 0.937 |
| test_v2, v1-proxy negatives | 613 + 504 | 0.957 | 0.974 | 0.762 | 0.708 |
| baseline¹: test_v1, official negatives | 781 + 812 | 0.998 | 0.998 | 0.962 | 0.934 |
| baseline¹: test_v2, v1-proxy negatives | 613 + 504 | 0.950 | 0.970 | 0.770 | 0.714 |

By source (AUC / IoU):

| source | test_v1 clean | test_v2 clean | test_v2 2× JPEG | test_v1, official negatives | test_v2, v1-proxy negatives | baseline¹: test_v1, official negatives | baseline¹: test_v2, v1-proxy negatives |
|---|---|---|---|---|---|---|---|
| CORD (PNG) | 1.000 / 0.928 | 1.000 / 0.912 | 0.529 / 0.031 | 1.000 / 0.928 | 1.000 / 0.912 | 1.000 / 0.924 | 1.000 / 0.907 |
| XFUND (PNG) | 0.978 / 0.895 | 0.977 / 0.836 | 0.487 / 0.001 | 0.988 / 0.895 | 0.983 / 0.836 | 0.987 / 0.884 | 0.976 / 0.820 |
| SROIE (JPEG) | 1.000 / 0.968 | 0.989 / 0.727 | 0.608 / 0.031 | — / 0.968 | — / 0.727 | — / 0.968 | — / 0.710 |
| WildReceipt (JPEG) | 1.000 / 0.937 | 0.921 / 0.514 | 0.564 / 0.018 | 1.000 / 0.937 | 0.935 / 0.514 | 1.000 / 0.936 | 0.939 / 0.538 |
| CORD + XFUND | 0.993 / 0.918 | 0.992 / 0.889 | 0.519 / 0.022 | 0.995 / 0.918 | 0.993 / 0.889 | 0.994 / 0.913 | 0.990 / 0.882 |

Training (val = full images, sliding window):

| epoch | train loss | val AUC | val AP | val IoU | best |
|---|---|---|---|---|---|
| 0 | 0.7401 | 0.982 | 0.984 | 0.733 | ✓ |
| 1 | 0.1298 | 0.995 | 0.996 | 0.880 | ✓ |
| 2 | 0.0663 | 0.994 | 0.995 | 0.907 | ✓ |
| 3 | 0.0506 | 0.995 | 0.996 | 0.922 | ✓ |
| 4 | 0.0430 | 0.995 | 0.996 | 0.932 | ✓ |
| 5 | 0.0361 | 0.994 | 0.996 | 0.939 | ✓ |
| 6 | 0.0329 | 0.996 | 0.996 | 0.938 | ✓ |
| 7 | 0.0281 | 0.994 | 0.996 | 0.944 | ✓ |
| 8 | 0.0279 | 0.995 | 0.996 | 0.948 | ✓ |
| 9 | 0.0243 | 0.995 | 0.996 | 0.948 | ✓ |
