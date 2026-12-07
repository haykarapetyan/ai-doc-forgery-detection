# SegFormer-B2 + SRM + degradation aug — test results

Config `configs/segformer_b2_srm_aug.yaml`: backbone nvidia/mit-b2, SRM branch on, degradation augmentations on, train negatives `authentic` (verified pairs), val negatives `authentic`. 10 epochs, seed 42. Best checkpoint by val auc+iou = epoch 9 (val AUC 0.986, IoU 0.861). Test negatives: verified pairs (`authentic`) unless the set name says otherwise. JPEG passes: q 60–95 with a per-image seed, the same for every model.

| set | images | AUC | AP | pixel F1 | pixel IoU |
|---|---|---|---|---|---|
| test_v1 clean | 781 + 623 | 0.986 | 0.990 | 0.909 | 0.862 |
| test_v1 1× JPEG | 781 + 623 | 0.968 | 0.980 | 0.845 | 0.787 |
| test_v1 2× JPEG | 781 + 623 | 0.963 | 0.977 | 0.831 | 0.771 |
| test_v1 3× JPEG | 781 + 623 | 0.961 | 0.976 | 0.824 | 0.763 |
| test_v2 clean | 613 + 613 | 0.795 | 0.843 | 0.513 | 0.464 |
| test_v2 1× JPEG | 613 + 613 | 0.708 | 0.756 | 0.319 | 0.281 |
| test_v2 2× JPEG | 613 + 613 | 0.692 | 0.740 | 0.294 | 0.258 |
| test_v2 3× JPEG | 613 + 613 | 0.693 | 0.738 | 0.287 | 0.249 |

By source (AUC / IoU):

| source | test_v1 clean | test_v1 1× JPEG | test_v1 2× JPEG | test_v1 3× JPEG | test_v2 clean | test_v2 1× JPEG | test_v2 2× JPEG | test_v2 3× JPEG |
|---|---|---|---|---|---|---|---|---|
| CORD (PNG) | 0.988 / 0.849 | 0.957 / 0.739 | 0.945 / 0.723 | 0.939 / 0.709 | 0.980 / 0.797 | 0.846 / 0.452 | 0.826 / 0.423 | 0.818 / 0.399 |
| XFUND (PNG) | 0.854 / 0.702 | 0.784 / 0.570 | 0.763 / 0.540 | 0.756 / 0.527 | 0.816 / 0.590 | 0.733 / 0.439 | 0.726 / 0.392 | 0.723 / 0.390 |
| SROIE (JPEG) | 0.998 / 0.931 | 0.990 / 0.878 | 0.990 / 0.868 | 0.989 / 0.864 | 0.856 / 0.552 | 0.788 / 0.356 | 0.750 / 0.321 | 0.770 / 0.312 |
| WildReceipt (JPEG) | 0.995 / 0.876 | 0.989 / 0.825 | 0.987 / 0.812 | 0.987 / 0.806 | 0.649 / 0.156 | 0.600 / 0.087 | 0.595 / 0.078 | 0.600 / 0.080 |
| CORD + XFUND | 0.968 / 0.806 | 0.928 / 0.689 | 0.914 / 0.669 | 0.908 / 0.655 | 0.953 / 0.736 | 0.821 / 0.449 | 0.802 / 0.413 | 0.796 / 0.396 |

Training (val = full images, sliding window):

| epoch | train loss | val AUC | val AP | val IoU | best |
|---|---|---|---|---|---|
| 0 | 0.8962 | 0.959 | 0.973 | 0.589 | ✓ |
| 1 | 0.3271 | 0.966 | 0.979 | 0.709 | ✓ |
| 2 | 0.2372 | 0.969 | 0.982 | 0.802 | ✓ |
| 3 | 0.2164 | 0.973 | 0.982 | 0.785 |  |
| 4 | 0.1918 | 0.978 | 0.987 | 0.849 | ✓ |
| 5 | 0.1782 | 0.979 | 0.987 | 0.853 | ✓ |
| 6 | 0.1562 | 0.984 | 0.989 | 0.853 | ✓ |
| 7 | 0.1404 | 0.983 | 0.988 | 0.852 |  |
| 8 | 0.1351 | 0.987 | 0.990 | 0.860 | ✓ |
| 9 | 0.1411 | 0.986 | 0.990 | 0.861 | ✓ |
