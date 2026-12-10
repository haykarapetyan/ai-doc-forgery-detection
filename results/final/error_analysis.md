# Error analysis: why WildReceipt is the weakest source on test_v2

Models: **B** = SegFormer-B2 + degradation aug, **ensemble** = max of B2 and B2 + aug maps. Clean and after 2× JPEG. IoU at threshold 0.5. A field counts as *not localised* when IoU < 0.1; the document counts as *flagged* when its image score ≥ 0.5. All numbers from the saved per-image CSVs.

## a) IoU vs field size and image resolution (test_v2)

**WildReceipt**, IoU of B / ensemble (clean → 2× JPEG):

| feature | bin | n | B clean | B 2× JPEG | ens clean | ens 2× JPEG |
|---|---|---|---|---|---|---|
| bbox height, px | <15 | 87 | 0.01 | 0.00 | 0.16 | 0.01 |
| bbox height, px | 15–20 | 70 | 0.04 | 0.06 | 0.55 | 0.06 |
| bbox height, px | 20–30 | 64 | 0.20 | 0.13 | 0.78 | 0.13 |
| bbox height, px | 30–45 | 33 | 0.37 | 0.12 | 0.85 | 0.12 |
| bbox height, px | ≥45 | 13 | 0.69 | 0.25 | 0.92 | 0.25 |
| mask area, % of image | <0.3% | 2 | 0.00 | 0.00 | 0.00 | 0.00 |
| mask area, % of image | 0.3–0.8% | 51 | 0.13 | 0.03 | 0.41 | 0.03 |
| mask area, % of image | 0.8–1.5% | 96 | 0.09 | 0.04 | 0.49 | 0.04 |
| mask area, % of image | 1.5–3% | 95 | 0.17 | 0.11 | 0.61 | 0.12 |
| mask area, % of image | ≥3% | 23 | 0.28 | 0.14 | 0.74 | 0.14 |
| image size, MP | <0.15 | 72 | 0.01 | 0.01 | 0.34 | 0.02 |
| image size, MP | 0.15–0.3 | 96 | 0.07 | 0.07 | 0.42 | 0.08 |
| image size, MP | 0.3–1 | 89 | 0.26 | 0.11 | 0.78 | 0.12 |
| image size, MP | 1–3 | 7 | 0.60 | 0.16 | 0.87 | 0.16 |
| image size, MP | ≥3 | 3 | 0.75 | 0.28 | 0.93 | 0.28 |

**CORD**, IoU of B / ensemble (clean → 2× JPEG):

| feature | bin | n | B clean | B 2× JPEG | ens clean | ens 2× JPEG |
|---|---|---|---|---|---|---|
| bbox height, px | 15–20 | 6 | 0.21 | 0.07 | 0.70 | 0.07 |
| bbox height, px | 20–30 | 38 | 0.57 | 0.22 | 0.83 | 0.24 |
| bbox height, px | 30–45 | 82 | 0.71 | 0.35 | 0.89 | 0.35 |
| bbox height, px | ≥45 | 71 | 0.81 | 0.37 | 0.93 | 0.37 |
| mask area, % of image | <0.3% | 62 | 0.73 | 0.39 | 0.87 | 0.41 |
| mask area, % of image | 0.3–0.8% | 118 | 0.70 | 0.31 | 0.89 | 0.31 |
| mask area, % of image | 0.8–1.5% | 13 | 0.63 | 0.18 | 0.91 | 0.18 |
| mask area, % of image | 1.5–3% | 4 | 0.65 | 0.00 | 0.94 | 0.00 |
| image size, MP | <0.15 | 2 | 0.41 | 0.19 | 0.77 | 0.19 |
| image size, MP | 0.15–0.3 | 8 | 0.38 | 0.02 | 0.78 | 0.02 |
| image size, MP | 0.3–1 | 51 | 0.60 | 0.22 | 0.86 | 0.22 |
| image size, MP | 1–3 | 100 | 0.72 | 0.35 | 0.90 | 0.36 |
| image size, MP | ≥3 | 36 | 0.90 | 0.46 | 0.93 | 0.46 |

Spearman correlation of IoU with log size inside each source (test_v2, clean):

| source | model | ρ(IoU, bbox height) | ρ(IoU, mask area %) | ρ(IoU, MP) |
|---|---|---|---|---|
| CORD | B | +0.56 | -0.08 | +0.49 |
| CORD | ensemble | +0.63 | +0.07 | +0.51 |
| XFUND | B | +0.54 | +0.73 | — (constant) |
| XFUND | ensemble | +0.48 | +0.47 | — (constant) |
| SROIE | B | +0.51 | +0.25 | +0.39 |
| SROIE | ensemble | +0.63 | +0.27 | +0.31 |
| WildReceipt | B | +0.60 | +0.16 | +0.51 |
| WildReceipt | ensemble | +0.81 | +0.24 | +0.58 |

Typical size by source (median over test forgeries):

| set | source | n | bbox height px | mask % | MP |
|---|---|---|---|---|---|
| test_v1 | CORD | 200 | 35 | 0.40 | 1.12 |
| test_v1 | XFUND | 84 | 48 | 0.05 | 8.70 |
| test_v1 | SROIE | 159 | 35 | 1.35 | 1.44 |
| test_v1 | WildReceipt | 338 | 21 | 1.36 | 0.23 |
| test_v2 | CORD | 197 | 38 | 0.38 | 1.12 |
| test_v2 | XFUND | 83 | 49 | 0.04 | 8.70 |
| test_v2 | SROIE | 66 | 28 | 1.48 | 0.92 |
| test_v2 | WildReceipt | 267 | 18 | 1.35 | 0.15 |

## b) Imprecise or not found at all

Forgeries with IoU < 0.1, split by the document score: *flagged but not localised* (score ≥ 0.5) vs *missed* (score < 0.5). Share of all forgeries of that source. `IoU≥0.1 & low score` = localised but under-confident.

| split | source | model | JPEG | n | IoU < 0.1, flagged | IoU < 0.1, missed | IoU ≥ 0.1, low score | IoU ≥ 0.1, flagged | P(IoU<0.1 \| flagged) | P(IoU<0.1 \| not flagged) |
|---|---|---|---|---|---|---|---|---|---|---|
| test_v2 | CORD | B | 0× | 197 | 0% | 13% | 0% | 87% | 0% | 100% |
| test_v2 | CORD | B | 2× | 197 | 3% | 50% | 2% | 46% | 5% | 96% |
| test_v2 | CORD | ensemble | 0× | 197 | 0% | 0% | 0% | 100% | 0% | — |
| test_v2 | CORD | ensemble | 2× | 197 | 3% | 49% | 2% | 46% | 6% | 96% |
| test_v2 | XFUND | B | 0× | 83 | 0% | 25% | 27% | 48% | 0% | 49% |
| test_v2 | XFUND | B | 2× | 83 | 1% | 51% | 22% | 27% | 4% | 70% |
| test_v2 | XFUND | ensemble | 0× | 83 | 0% | 5% | 45% | 51% | 0% | 10% |
| test_v2 | XFUND | ensemble | 2× | 83 | 1% | 49% | 23% | 27% | 4% | 68% |
| test_v2 | SROIE | B | 0× | 66 | 6% | 27% | 0% | 67% | 8% | 100% |
| test_v2 | SROIE | B | 2× | 66 | 3% | 52% | 0% | 45% | 6% | 100% |
| test_v2 | SROIE | ensemble | 0× | 66 | 2% | 8% | 0% | 91% | 2% | 100% |
| test_v2 | SROIE | ensemble | 2× | 66 | 3% | 52% | 0% | 45% | 6% | 100% |
| test_v2 | WildReceipt | B | 0× | 267 | 3% | 74% | 0% | 23% | 10% | 100% |
| test_v2 | WildReceipt | B | 2× | 267 | 5% | 84% | 0% | 11% | 30% | 100% |
| test_v2 | WildReceipt | ensemble | 0× | 267 | 2% | 26% | 0% | 72% | 3% | 100% |
| test_v2 | WildReceipt | ensemble | 2× | 267 | 6% | 82% | 0% | 12% | 31% | 100% |
| test_v2 | all | B | 0× | 613 | 2% | 43% | 4% | 52% | 3% | 92% |
| test_v2 | all | B | 2× | 613 | 3% | 65% | 4% | 28% | 11% | 95% |
| test_v2 | all | ensemble | 0× | 613 | 1% | 13% | 6% | 80% | 1% | 68% |
| test_v2 | all | ensemble | 2× | 613 | 4% | 64% | 4% | 29% | 12% | 94% |
| test_v1 | WildReceipt | B | 0× | 338 | 0% | 2% | 0% | 98% | 0% | 100% |
| test_v1 | WildReceipt | B | 2× | 338 | 0% | 3% | 0% | 97% | 0% | 100% |
| test_v1 | WildReceipt | ensemble | 0× | 338 | 0% | 0% | 0% | 100% | 0% | — |
| test_v1 | WildReceipt | ensemble | 2× | 338 | 0% | 3% | 0% | 97% | 0% | 100% |
| test_v1 | all | B | 0× | 781 | 0% | 4% | 4% | 92% | 0% | 47% |
| test_v1 | all | B | 2× | 781 | 0% | 9% | 3% | 87% | 0% | 72% |
| test_v1 | all | ensemble | 0× | 781 | 0% | 0% | 5% | 95% | 0% | 5% |
| test_v1 | all | ensemble | 2× | 781 | 0% | 9% | 4% | 87% | 0% | 71% |

## c) WildReceipt: test_v1 vs test_v2 — generator or size?

**Stratified by bbox height** (mean IoU, n in brackets):

| model | JPEG | bbox height | test_v1 (Gemini) | test_v2 (GPT-Image-2) |
|---|---|---|---|---|
| B | 0× | <15 | 0.81 (75) | 0.01 (87) |
| B | 0× | 15–20 | 0.84 (85) | 0.04 (70) |
| B | 0× | 20–30 | 0.86 (67) | 0.20 (64) |
| B | 0× | 30–45 | 0.91 (58) | 0.37 (33) |
| B | 0× | ≥45 | 0.93 (53) | 0.69 (13) |
| B | 2× | <15 | 0.76 (75) | 0.00 (87) |
| B | 2× | 15–20 | 0.79 (85) | 0.06 (70) |
| B | 2× | 20–30 | 0.82 (67) | 0.13 (64) |
| B | 2× | 30–45 | 0.83 (58) | 0.12 (33) |
| B | 2× | ≥45 | 0.79 (53) | 0.25 (13) |
| ensemble | 0× | <15 | 0.85 (75) | 0.16 (87) |
| ensemble | 0× | 15–20 | 0.91 (85) | 0.55 (70) |
| ensemble | 0× | 20–30 | 0.92 (67) | 0.78 (64) |
| ensemble | 0× | 30–45 | 0.94 (58) | 0.85 (33) |
| ensemble | 0× | ≥45 | 0.95 (53) | 0.92 (13) |
| ensemble | 2× | <15 | 0.75 (75) | 0.01 (87) |
| ensemble | 2× | 15–20 | 0.79 (85) | 0.06 (70) |
| ensemble | 2× | 20–30 | 0.82 (67) | 0.13 (64) |
| ensemble | 2× | 30–45 | 0.83 (58) | 0.12 (33) |
| ensemble | 2× | ≥45 | 0.79 (53) | 0.25 (13) |

**Size-matched means.** test_v1 WildReceipt forgeries reweighted so that their joint distribution of (bbox-height bin × MP bin) equals that of test_v2; cells without v1 examples are dropped from both.

| model | JPEG | test_v1 raw | test_v1 size-matched to v2 | test_v2 | gap explained by size |
|---|---|---|---|---|---|
| B | 0× | 0.864 | 0.847 | 0.141 (n=266/267) | 2% |
| B | 2× | 0.796 | 0.787 | 0.073 (n=266/267) | 1% |
| ensemble | 0× | 0.910 | 0.899 | 0.533 (n=266/267) | 3% |
| ensemble | 2× | 0.794 | 0.785 | 0.078 (n=266/267) | 1% |

**Same field, other generator.** test_v1 and test_v2 share spec_ids: the same source document, the same field and the same replacement string, edited by Gemini (v1) and by GPT-Image-2 (v2). Pairs kept only if the metadata bboxes are equal, so the size is identical by construction.

| source | model | JPEG | pairs | IoU test_v1 | IoU test_v2 | v2 worse by > 0.3 | v2 better by > 0.3 |
|---|---|---|---|---|---|---|---|
| CORD | B | 0× | 49 | 0.857 | 0.660 | 27% | 2% |
| CORD | B | 2× | 49 | 0.718 | 0.358 | 47% | 10% |
| CORD | ensemble | 0× | 49 | 0.914 | 0.901 | 2% | 2% |
| CORD | ensemble | 2× | 49 | 0.714 | 0.358 | 47% | 10% |
| XFUND | B | 0× | 17 | 0.774 | 0.678 | 12% | 0% |
| XFUND | B | 2× | 17 | 0.580 | 0.392 | 29% | 0% |
| XFUND | ensemble | 0× | 17 | 0.848 | 0.795 | 0% | 0% |
| XFUND | ensemble | 2× | 17 | 0.543 | 0.380 | 24% | 0% |
| SROIE | B | 0× | 14 | 0.947 | 0.420 | 57% | 0% |
| SROIE | B | 2× | 14 | 0.914 | 0.236 | 86% | 0% |
| SROIE | ensemble | 0× | 14 | 0.955 | 0.683 | 29% | 0% |
| SROIE | ensemble | 2× | 14 | 0.913 | 0.236 | 79% | 0% |
| WildReceipt | B | 0× | 46 | 0.858 | 0.147 | 80% | 0% |
| WildReceipt | B | 2× | 46 | 0.789 | 0.059 | 89% | 0% |
| WildReceipt | ensemble | 0× | 46 | 0.907 | 0.477 | 50% | 0% |
| WildReceipt | ensemble | 2× | 46 | 0.784 | 0.059 | 89% | 0% |
| all | B | 0× | 126 | 0.856 | 0.449 | 48% | 1% |
| all | B | 2× | 126 | 0.747 | 0.240 | 64% | 4% |
| all | ensemble | 0× | 126 | 0.907 | 0.708 | 22% | 1% |
| all | ensemble | 2× | 126 | 0.739 | 0.238 | 63% | 4% |

## Field type, WildReceipt test_v2 (ensemble, clean; types with n ≥ 10)

| field | n | IoU | share IoU < 0.1 | median bbox h |
|---|---|---|---|---|
| Tel_key | 12 | 0.25 | 58% | 14 |
| Store_addr_key | 77 | 0.51 | 30% | 18 |
| Prod_item_key | 33 | 0.53 | 24% | 17 |
| Telephone_key | 130 | 0.58 | 24% | 18 |

## TruFor on WildReceipt test_v2 by bbox height (clean)

| bbox height | n | TruFor IoU | B IoU | ensemble IoU |
|---|---|---|---|---|
| <15 | 87 | 0.20 | 0.01 | 0.16 |
| 15–20 | 70 | 0.35 | 0.04 | 0.55 |
| 20–30 | 64 | 0.59 | 0.20 | 0.78 |
| 30–45 | 33 | 0.55 | 0.37 | 0.85 |
| ≥45 | 13 | 0.69 | 0.69 | 0.92 |

