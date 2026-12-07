# SegFormer-B2 + degradation aug — test results

Config `configs/segformer_b2_aug.yaml`: backbone nvidia/mit-b2, SRM branch off, degradation augmentations on, train negatives `authentic` (verified pairs), val negatives `authentic`. 10 epochs, seed 42. Best checkpoint by val auc+iou = epoch 6 (val AUC 0.981, IoU 0.857). Test negatives: verified pairs (`authentic`) unless the set name says otherwise. JPEG passes: q 60–95 with a per-image seed, the same for every model.

| set | images | AUC | AP | pixel F1 | pixel IoU |
|---|---|---|---|---|---|
| test_v1 clean | 781 + 623 | 0.985 | 0.990 | 0.893 | 0.846 |
| test_v1 1× JPEG | 781 + 623 | 0.969 | 0.981 | 0.829 | 0.770 |
| test_v1 2× JPEG | 781 + 623 | 0.964 | 0.978 | 0.814 | 0.753 |
| test_v1 3× JPEG | 781 + 623 | 0.965 | 0.978 | 0.808 | 0.745 |
| test_v2 clean | 613 + 613 | 0.813 | 0.854 | 0.465 | 0.417 |
| test_v2 1× JPEG | 613 + 613 | 0.711 | 0.759 | 0.273 | 0.237 |
| test_v2 2× JPEG | 613 + 613 | 0.698 | 0.744 | 0.247 | 0.212 |
| test_v2 3× JPEG | 613 + 613 | 0.693 | 0.740 | 0.240 | 0.204 |

By source (AUC / IoU):

| source | test_v1 clean | test_v1 1× JPEG | test_v1 2× JPEG | test_v1 3× JPEG | test_v2 clean | test_v2 1× JPEG | test_v2 2× JPEG | test_v2 3× JPEG |
|---|---|---|---|---|---|---|---|---|
| CORD (PNG) | 0.985 / 0.818 | 0.952 / 0.718 | 0.939 / 0.704 | 0.936 / 0.692 | 0.973 / 0.703 | 0.844 / 0.353 | 0.808 / 0.322 | 0.805 / 0.310 |
| XFUND (PNG) | 0.883 / 0.704 | 0.838 / 0.549 | 0.826 / 0.515 | 0.815 / 0.509 | 0.823 / 0.575 | 0.746 / 0.381 | 0.709 / 0.320 | 0.722 / 0.296 |
| SROIE (JPEG) | 0.995 / 0.917 | 0.988 / 0.868 | 0.990 / 0.850 | 0.990 / 0.848 | 0.871 / 0.484 | 0.765 / 0.350 | 0.743 / 0.314 | 0.764 / 0.302 |
| WildReceipt (JPEG) | 0.995 / 0.864 | 0.992 / 0.810 | 0.991 / 0.796 | 0.992 / 0.788 | 0.667 / 0.140 | 0.600 / 0.079 | 0.609 / 0.072 | 0.592 / 0.072 |
| CORD + XFUND | 0.969 / 0.784 | 0.930 / 0.668 | 0.915 / 0.648 | 0.912 / 0.638 | 0.944 / 0.665 | 0.819 / 0.362 | 0.787 / 0.321 | 0.785 / 0.306 |

Training (val = full images, sliding window):

| epoch | train loss | val AUC | val AP | val IoU | best |
|---|---|---|---|---|---|
| 0 | 0.8929 | 0.950 | 0.963 | 0.520 | ✓ |
| 1 | 0.3504 | 0.969 | 0.979 | 0.693 | ✓ |
| 2 | 0.2377 | 0.977 | 0.985 | 0.792 | ✓ |
| 3 | 0.2253 | 0.966 | 0.977 | 0.770 |  |
| 4 | 0.2064 | 0.978 | 0.986 | 0.827 | ✓ |
| 5 | 0.1843 | 0.980 | 0.988 | 0.844 | ✓ |
| 6 | 0.1619 | 0.981 | 0.988 | 0.857 | ✓ |
| 7 | 0.1500 | 0.977 | 0.984 | 0.849 |  |
| 8 | 0.1462 | 0.979 | 0.986 | 0.859 |  |
| 9 | 0.1429 | 0.979 | 0.986 | 0.858 |  |
