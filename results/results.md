# Results log

All results go here immediately, including negative ones. Each entry: date, config, data split, numbers, short conclusion.

## Main table

| Model | v1 test AUC | v1 test IoU | v2 AUC | v2 IoU | v2 after 2× JPEG AUC |
|---|---|---|---|---|---|
| TruFor zero-shot (paper¹) | 0.751 | 0.358 | 0.599² | — | — |
| DocTamper zero-shot (paper¹) | 0.563 | 0.020 | 0.585² | — | — |
| TruFor zero-shot (reproduced) | | | | | |
| TruFor fine-tuned on v1 | | | | | |
| SegFormer-B2 | | | | | |
| SegFormer-B2 + SRM | | | | | |

¹ From `dataset_info.json` / README of AIForge-Doc v1 and v2. **The initial project plan listed TruFor IoU = 0.020 — that is DocTamper's number; TruFor is 0.358** (F1 0.434, pixel-AUC 0.916).
² The v2 paper number uses all 3066 forged + 3066 authentic (train+test), not the test split.

Evaluation sets for trained models (see `data/splits.json`, explained below):
- **v1 test**: 812 official test forgeries vs `authentic_clean` (451). `authentic_official` (812) is for zero-shot only.
- **v2 test**: 613 official test forgeries vs `authentic_paired` (504).

## Log

### 2026-11-27 — Data audit, splits, shortcut check, code skeleton

**Environment.** Local `.venv` (Python 3.12), torch 2.15.0 **CPU build** (the cu128 wheel did not end up installed), transformers 5.24.1, albumentations 2.0.8. Laptop GPU RTX 4050 is unused for now.

#### Data facts (`notebooks/01_explore.ipynb`)

- v1: 4061 forged (3249 train / 812 test) + 4061 authentic. v2: 3066 forged (2453 / 613), **no authentic images on the HF hub**. They are only in a Google Drive zip, together with `source_mapping.csv`.
- Generators in v1: Gemini 2.5 Flash Image 3639, Ideogram v2 Edit 422 (Ideogram is never used on WildReceipt).
- All files are RGB PNGs. 61 carry an ICC profile, spread evenly across forged and authentic (22 / 20 / 19). Masks are always 0/255 at image size, and 99.8% are exactly the bbox rectangle.
- Forgeries are small: the median mask is **1.1% of the image** for Gemini, 0.27% for Ideogram and 0.76% for GPT-Image-2. The median bbox height is 31 px; 12% of fields are wider than 512 px.
- Images: median ~1 MP, from 0.03 to 35 MP (SROIE A4 scans at 4961×7016). Some WildReceipt images are smaller than 512 px, so patches are padded with white.
- The most-tampered fields are phone numbers (931), free text (880) and addresses (457). Amounts and dates are a minority, unlike what the project summary assumes.

#### Source-document IDs and leakage

There is no usable document ID in the metadata. v1 `metadata.jsonl` has no `image_id`, even though the README claims it does. 12 v1 `spec_id`s are reused for different documents. Authentic filenames mix sha1 / `cord_N` / SROIE ids, including `(1)`/`(2)` duplicate files. Only v2 has `image_id`.

**Decision:** recover the document from pixels (`src/build_splits.py`). A forgery is identical to its source outside the bbox.
- Exact link: RMS on 64×64 thumbnails with both bboxes blanked < 1 → 11 733 links.
- Fine link (same document at another resolution, or with a different forged field): coarse RMS < 8 **and** Pearson correlation on 128×128 thumbnails ≥ 0.9 → 427 links.
- The thresholds were chosen by eye on borderline pairs. Pairs at 0.90–0.98 were all the same document; pairs at 0.7–0.87 were mostly different SROIE receipts on mostly-white A4 pages. RMS alone would merge any two SROIE scans; with RMS < 6 one cluster grew to 81 images.
- Result: **4047 documents** (images per doc: 1→357, 2→1190, 3→1874, 4→476, 5–13→150; largest cluster 13).
- Validation against v2 `image_id`: all 3061/3061 v1↔v2 same-spec pairs and all 1362/1362 "authentic filename = image_id" pairs land in the same doc (recall 100% on known pairs). 140 docs contain >1 distinct v2 `image_id`. 129 of those links are exact pixel matches, i.e. **real duplicates inside the source datasets** (e.g. CORD `cord_00015` = `cord_00835`).

**Leakage in the official splits:**
- **485 of 613 v2 test specs (79%) are v1 *train* specs**: same document, same field, same replacement string. Training on official v1 train and testing on v2 test would not test an unseen generator on unseen documents.
- **535 of 812 official v1 test authentic images are the sources of v1 train forgeries.**
- Only 146 of 812 v1 test forgeries have their own authentic image in the dataset. The official v1 test negatives mostly come from other documents, with a different source mix: 0 SROIE, 262 XFUND among negatives vs 189 SROIE, 84 XFUND among forgeries.
- WildReceipt has resized copies of the same receipt in both official train and test.

**Splits (`data/splits.json`, seed 42).** Test forgeries keep their official membership. Every document that touches a test set is removed from train/val. Val is 10% of the remaining docs, stratified by source.

| split | forged | authentic |
|---|---|---|
| train | 2408 | 2799 |
| val | 261 | 297 |
| test_v1 | 812 | clean 451 / paired 139 / official 812 (zero-shot only) |
| test_v2 | 613 | paired 504 |
| v2_train_pool (plan B2 few-shot) | 1894 | paired 1828 |

`data/splits.json` is committed (POSIX paths relative to the repo root), so every machine uses the same split; rebuilding it gives identical numbers. Train/val ∩ tests = 0 documents; train ∩ val = 0. 2669 of 3249 v1 train forgeries remain (−18%). Keeping the official v1 test authentics would have cost ~560 more forgeries, so trained models use `authentic_clean` = official test authentics whose doc has no v1 train forgery, plus paired authentics.

#### Shortcut check (`src/shortcut_check.py`, `results/shortcut_check.json`)

Features: width, height, aspect, log pixels, log file size, bytes per pixel, PNG mode, PNG chunks, and optionally JPEG 8×8 blockiness. "→" means fit on train and evaluate on the test set; "cv" means 5-fold CV grouped by document inside that set.

| features | model | train cv | v1 official → / cv | v1 clean → / cv | v1 paired → / cv | v2 paired → / cv |
|---|---|---|---|---|---|---|
| meta | logreg | 0.516 | 0.583 / 0.635 | 0.545 / 0.642 | 0.574 / 0.596 | 0.512 / 0.516 |
| meta | GBM | 0.513 | 0.609 / 0.662 | 0.552 / 0.684 | 0.556 / 0.595 | 0.516 / 0.495 |
| meta+blockiness | logreg | 0.515 | 0.574 / 0.633 | 0.530 / 0.634 | 0.584 / 0.601 | 0.513 / 0.514 |
| meta+blockiness | GBM | 0.518 | 0.628 / 0.661 | 0.544 / 0.684 | 0.548 / 0.636 | 0.511 / 0.513 |

**Conclusion: passed, every AUC < 0.7.** The container (PNG, metadata, compression) does not leak the label: train and v2 are ≈ 0.51. Inside the v1 test sets a classifier reaches 0.60–0.68 because forgeries and negatives come from different source mixes, and resolution correlates with source. This is a confound of the v1 test set, not of the files. → Report v1 metrics per source dataset too; v1 image-level AUC is partly a "which source" signal.

#### Code skeleton + CPU smoke test (`src/smoke_test.py`, `configs/smoke.yaml`, `results/smoke_test.json`)

- `dataset.py`: 512 patches at native resolution, mask-centred crops (p=0.7), 1–3 JPEG passes (q 60–95) + downscale + blur on a 528 window, then a random 512 crop so the JPEG grid is not patch-aligned; `sliding_windows`.
- `model.py`: MiT-B2 (pretrained `nvidia/mit-b2`, 25.7 M params with the noise branch) + 30 fixed SRM kernels (all zero-sum, TLU ±3) → CNN at strides 4–32, concat+1×1 fusion per level, SegFormer MLP decoder; `use_noise=False` fallback. Image score = mean of the top 0.1% pixels.
- `losses.py`: BCE + soft Dice pooled over the batch.
- `eval.py`: sliding window (stride 384) with averaging, AUC/AP, per-image pixel F1/IoU at 0.5, JPEG degradation `--jpeg 0 1 2 3` with fixed qualities.
- Smoke test on 3 small val images (2 forged WildReceipt + 1 authentic): shapes OK, both branches get gradients, loss falls 1.754 → 1.585 in 8 steps on a fixed batch, sliding-window eval and metrics work, clean and after JPEG. **2.0 s per step on CPU (batch 3×512²)**, 19 s in total. The metrics are meaningless after 8 steps.

#### Open questions

1. ~~The TruFor IoU baseline in the initial project plan was wrong (0.020 → 0.358), so the target "v1 IoU ≥ 0.30" was below the TruFor zero-shot baseline.~~ **Resolved 2026-11-29:** the v1 target is now IoU ≥ 0.45.
2. **v2 authentic images:** for now the v2 negatives are the v1 authentic images of the same documents. That should be equivalent: outside the mask, v2 forgeries match these v1 authentics with RMS = 0 on the 64×64 thumbnails (not verified at full resolution), and the shortcut check on v2 = 0.51. Still, 108/613 v2 test forgeries have no negative. Download the full package from Google Drive (AIForge-Doc-v2.0.zip) to get all 3066 pairs and `source_mapping.csv`, which would also verify the doc IDs.
3. Comparing with the paper's v2 number requires evaluating TruFor on all 3066+3066 images as in the paper, while our model is evaluated on the clean test split only. Report both, and do not put them in the same column without a footnote.
4. SROIE pairs with correlation 0.80–0.90 were not checked one by one. A few duplicates may remain unmerged (low risk: SROIE is 8% of v2 test).
5. Ideogram covers only 422 v1 forgeries and never WildReceipt, so "per generator" analysis on v1 is confounded with source.
6. Install the CUDA build of torch (cu128) for the RTX 4050 if local short trainings are wanted; the main training stays on RunPod/Vast.
