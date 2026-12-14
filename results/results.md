# Results log

All results go here immediately, including negative ones. Each entry: date, config, data split, numbers, short conclusion.

## Main table

| Model | v1 test AUC | v1 test IoU | v2 AUC | v2 IoU | v2 after 2× JPEG AUC |
|---|---|---|---|---|---|
| TruFor zero-shot (paper¹) | 0.751 | 0.358 | 0.599² | — | — |
| DocTamper zero-shot (paper¹) | 0.563 | 0.020 | 0.585² | — | — |
| TruFor zero-shot (reproduced³) | 0.694 | 0.334 | 0.624 | 0.224 | 0.509 |
| TruFor fine-tuned on v1 | | | | | |
| SegFormer-B2 | 0.997 | 0.934 | 0.952 | 0.714 | 0.563 |
| SegFormer-B2 + degradation aug | 0.985 | 0.846 | 0.813 | 0.417 | 0.698 |
| SegFormer-B2 + SRM + degradation aug | 0.986 | 0.862 | 0.795 | 0.464 | 0.692 |
| SegFormer-B2, unverified negatives (ablation) | 0.998 | 0.937 | 0.959 | 0.708 | 0.548 |
| Ensemble SegFormer-B2 + B2-aug, max of maps | 0.994 | 0.907 | 0.933 | 0.696 | 0.695 |
| Ensemble SegFormer-B2 + B2-aug, max of scores | 0.994 | 0.907 | 0.932 | 0.696 | 0.694 |

¹ From `dataset_info.json` / README of AIForge-Doc v1 and v2. **The initial project plan listed TruFor IoU = 0.020 — that is DocTamper's number; TruFor is 0.358** (F1 0.434, pixel-AUC 0.916).
² The v2 paper number uses all 3066 forged + 3066 authentic (train+test), not the test split.
³ Our test splits with verified-pair negatives (v1: 781 + 623 after the v1.0.1 removals, v2: 613 + 613), not the paper's sets. Before the removals v1 IoU was 0.343 (812 + 641). Images above 1.7 MP are tiled (see the 2026-11-30 entry). Image AUC from TruFor's detection score; IoU at threshold 0.5, mean over forged images.

Evaluation sets for trained models (`data/splits.json`, key `authentic`; updated 2026-11-29 and 2026-12-03, see the log):
- **v1 test**: 781 official test forgeries vs 623 verified paired authentics (812 / 641 before the v1.0.1 removals). `authentic_official` (812) is for zero-shot comparison only.
- **v2 test**: 613 official test forgeries vs their 613 real v2 authentics.
- **v2 all (paper protocol)**: `v2_all_zero_shot` = 3066 + 3066, for zero-shot baselines only (its train part shares documents with our train).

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

**Splits (`data/splits.json`, seed 42)** — *superseded on 2026-11-29 (verified-pair negatives), see below.* Test forgeries keep their official membership. Every document that touches a test set is removed from train/val. Val is 10% of the remaining docs, stratified by source.

| split | forged | authentic |
|---|---|---|
| train | 2408 | 2799 |
| val | 261 | 297 |
| test_v1 | 812 | clean 451 / paired 139 / official 812 (zero-shot only) |
| test_v2 | 613 | paired 504 |
| v2_train_pool (plan B2 few-shot) | 1894 | paired 1828 |

`data/splits.json` is committed (POSIX paths relative to the repo root), so every machine uses the same split; rebuilding it gives identical numbers. Train/val ∩ tests = 0 documents; train ∩ val = 0. 2669 of 3249 v1 train forgeries remain (−18%). Keeping the official v1 test authentics would have cost ~560 more forgeries, so trained models use `authentic_clean` = official test authentics whose doc has no v1 train forgery, plus paired authentics.

#### Shortcut check (`src/shortcut_check.py`, `results/shortcut_check.json`) — *re-run on 2026-11-29, see below*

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
2. ~~v2 authentic images: v1 authentics used as a proxy; assumed equivalent.~~ **Resolved 2026-11-29, and the assumption was wrong:** at full resolution 1030/2554 v1 proxies differ from the real v2 authentic (see the 2026-11-29 entry). The real v2 authentics are now used.
3. Comparing with the paper's v2 number requires evaluating TruFor on all 3066+3066 images as in the paper (`v2_all_zero_shot`), while our model is evaluated on the test split only. Report both, and do not put them in the same column without a footnote.
4. SROIE pairs with correlation 0.80–0.90 were not checked one by one. ~~A few duplicates may remain unmerged.~~ The source mapping found no missed v2 leak (2026-11-29); unmerged duplicates among v1-only documents cannot be ruled out.
5. Ideogram covers only 422 v1 forgeries and never WildReceipt, so "per generator" analysis on v1 is confounded with source.
6. Install the CUDA build of torch (cu128) for the RTX 4050 if local short trainings are wanted; the main training stays on RunPod/Vast.

### 2026-11-29 — Full v2 package: source mapping, real v2 negatives, decoder mismatch

Input: `AIForge-Doc-v2.0.zip` (6.7 GB, 9202 files), unzipped to `data/AIForge-Doc-v2.0/`. Scripts: `src/verify_v2_full.py` → `results/v2_full_check.json`; `src/build_splits.py` now also reads the package.

#### Package integrity
- The forged images and masks on the HF hub are byte-identical to the package copies (6132/6132). The metadata is identical too.
- `authentic_sha256` matches for all 3066 authentics (`verified = True` for all).
- v2 forged vs v2 authentic: identical outside the mask for 3066/3066, different inside the mask for 3066/3066. This confirms the README claim.

#### Our documents vs `source_mapping.csv`
- Each of the 3066 specs has its own source file (3066 distinct files). The mapping therefore cannot test "one file split into two docs" (0 such pairs). Recall was already checked via `image_id` (100%).
- Adding the 3066 v2 authentics to the pixel matching created no new document: still 4047 docs, and every v2 authentic joined the doc of its forgery.
- **165 pairs of different source files ended up in one doc.** Full-resolution check of the v2 authentics:

| source | pairs | what they are | verdict |
|---|---|---|---|
| byte-identical files under different names (CORD 2, SROIE 35) | 37 | same sha256 | true duplicates |
| CORD, same size | 78 | corr ≈ 1.000, mean abs diff 0.13 | true duplicates (re-encoded) |
| WildReceipt, same/different size | 21 + 12 | corr 0.98–1.00 | true duplicates (resized copies) |
| SROIE | 8 | corr 0.60–0.72 | unclear: re-scan or same-store receipt |
| XFUND | 9 | corr 0.35–0.77, ~8% pixels differ by >30 | **false merges** (same form template, different content) |

- So ~17 pairs are over-merged. That is the safe direction: the split is stricter, nothing leaks.
- **Leak check: no missed leak.** We mapped 5104 train/val and 2576 test images to their source file (via spec, or via identical pixels to a v2 authentic) and compared them; nothing is shared. Shared source files 0, shared identical pixel arrays 0, shared doc_ids 0.

#### Full resolution: v2 authentic vs v1 authentic of the same document

| source | same-shape pairs | identical outside the v2 mask |
|---|---|---|
| CORD | 813 | 738 |
| SROIE | 262 | 74 |
| WildReceipt | 1127 | 99 |
| XFUND | 334 | 326 |
| **total** | **2554** | **1524** (+3 only at another resolution, 509 docs without a v1 authentic) |

- Where they differ, the difference is small but dense: median 12–13% of pixels differ, typical max 9 levels, mean 0.2.
- This looks like **a different JPEG decode** of the same JPEG original: WildReceipt and SROIE are JPEG sources, CORD and XFUND are PNG and mostly identical. The remaining CORD differences come from duplicate copies picked as "the" v1 authentic.
- **Which decode were the forgeries made from?** v1 forgery vs v2 authentic of the same spec: identical outside the mask for **3061/3061**. v1 forgery vs v1 authentic of the same doc: CORD 752/827, SROIE 442/766, **WildReceipt 131/1428**, XFUND 328/336.
- So **v1 authentic files of WildReceipt/SROIE are not the image the forgeries were made from.** A detector trained on (v1 forged, v1 authentic) can separate them by the decoder fingerprint on every pixel, not by the forgery. The metadata shortcut check cannot see this. The previous v2 proxy negatives had the same flaw.

**Decision: negatives = verified pairs only** (`data/pairs.csv`). For each forgery, the negative is an authentic that equals it outside the mask at full resolution. Candidates, in order: the v2 authentic of the same spec (for v1, only with the same bbox, because spec_ids are reused), then a v1 authentic of the same document. The two images then differ only inside the mask, so no global shortcut is possible by construction.
- Pairs found: via v2 same spec 6127 (3066 v2 + 3061 v1), via v1 same doc 472, none 528 (v1-only forgeries whose v1 authentic is the other decode).
- Unverified lists are kept for zero-shot comparison and ablation: `test_v1.authentic_official`, `test_v2.authentic_v1_proxy`, `train/val.authentic_unverified`.

#### New splits (`data/splits.json`)

| split | forged | negatives (`authentic`) | other keys |
|---|---|---|---|
| train | 2407 | 2089 | unverified 2992 |
| val | 262 | 227 | unverified 303 |
| test_v1 | 812 | 641 | official 812 (zero-shot only) |
| test_v2 | 613 | **613 real v2 authentics** | v1 proxy 504 |
| v2_train_pool | 1894 | 1894 | — |
| v2_all_zero_shot | 3066 | 3066 | paper protocol |

- Train+val forgeries are unchanged (2669). Val was redrawn once: it is now ordered by a stable document key (the smallest v1 path), so it no longer depends on row order.
- Overlap check by document over all keys (official set excluded): train/val ∩ tests = 0, train ∩ val = 0, v2_train_pool ∩ tests = 0.
- The official v1 test authentics share 615 docs with train/val. That is expected: they are zero-shot only.

#### Shortcut check, re-run with the new negatives

"→" = fit on train (verified pairs), evaluate on the set; "cv" = 5-fold CV grouped by document inside the set.

| features | model | train cv | v1 test → / cv | v1 official → / cv | **v2 test → / cv** | v2 v1-proxy → / cv | v2 all → / cv |
|---|---|---|---|---|---|---|---|
| meta | logreg | 0.533 | 0.492 / 0.554 | 0.486 / 0.632 | **0.505 / 0.504** | 0.519 / 0.508 | 0.505 / 0.505 |
| meta | GBM | 0.553 | 0.543 / 0.590 | 0.588 / 0.654 | **0.506 / 0.494** | 0.516 / 0.497 | 0.553 / 0.499 |
| meta+blockiness | logreg | 0.533 | 0.493 / 0.554 | 0.489 / 0.630 | **0.505 / 0.505** | 0.519 / 0.505 | 0.505 / 0.505 |
| meta+blockiness | GBM | 0.549 | 0.534 / 0.579 | 0.587 / 0.656 | **0.487 / 0.525** | 0.500 / 0.509 | 0.566 / 0.517 |

**Conclusion: passed, every AUC < 0.7.**
- On v2 test with real negatives, every single feature has AUC 0.50: same size, same resolution, same container.
- With verified pairs, the v1 test confound drops from 0.60–0.68 to 0.55–0.59 (CV inside the set). The official v1 set stays at 0.63–0.66, so it remains zero-shot only.
- Caveat: this check covers metadata only. The decoder mismatch above is a pixel-level shortcut the check cannot see; verified pairs are the remedy.

#### Open questions (new)
7. 528 v1-only forgeries have no verified negative (mostly WildReceipt/SROIE). They stay in train as positives, but their documents give no negatives. Generating negatives by re-decoding the original JPEGs is impossible without the source JPEG files.
8. Ablation worth one short run: train with `authentic_unverified` vs verified pairs. If the unverified model scores much higher on v1 test but lower on v2, it learned the decoder fingerprint.
9. The 9 false XFUND merges could be split with a full-resolution check (corr < 0.9) inside `build_splits.py`. This is low priority: it only removes a few documents from train.

### 2026-11-30 — TruFor zero-shot, reproduced on our test splits

Script: `src/eval_trufor.py` → `results/trufor_zero_shot_test_{v1,v2}.json` + `_per_image.csv`. GPU: RTX 4050 Laptop (6 GB), torch 2.15.0+cu134.

#### Setup (about 25 min, within the 3 h time box)
- Code: `grip-unina/TruFor`, commit ae54475, cloned to `third_party/TruFor` (gitignored). Weights: the official `TruFor_weights.zip`, MD5 checked (7bee48f3…), epoch 81. Extra packages: `yacs`, `timm`.
- The checkpoint failed to load with torch ≥ 2.6 (`weights_only=True` rejects numpy scalars). Fix: allowlist the numpy scalar/dtype types and keep `weights_only=True`, instead of unpickling arbitrary objects.
- Inference is as in `test_docker/src/trufor_test.py`: RGB/256, full image, softmax map, sigmoid detection score.

#### Deviation: tiling of large images
- MiT-B2 attention is quadratic in the number of tokens. Memory probe on the 6 GB GPU: 1.64 MP fits in 3.3 GB (1.2 s). 2.36 MP takes 12 s and 3.2 MP takes 36 s, because Windows spills VRAM to RAM. The largest SROIE scans are ~35 MP, which cannot be done in one pass.
- Images > 1.7 MP are split into 1280 px tiles with 256 px overlap. Tile maps are averaged. The image score is the max over tiles: an image counts as forged if any part is.
- Tiled images: v2 141 forged + 141 authentic, v1 245 + 143. The max over tiles inflates the scores of large images. Both classes are affected under the paired design, but v1 has more tiled forged than tiled authentic images, so non-tiled images are reported separately.
- Runtime: v2 60 min, v1 122 min.

#### Results

| set | images | AUC (det) | AP | AUC (top-k map) | pixel F1 | pixel IoU | F1 / IoU, TruFor protocol⁴ |
|---|---|---|---|---|---|---|---|
| v1 test, all | 812 + 641 | **0.694** | 0.678 | 0.645 | 0.423 | **0.343** | 0.425 / 0.343 |
| v1 test, not tiled | 567 + 498 | 0.689 | 0.640 | 0.649 | 0.458 | 0.371 | 0.460 / 0.372 |
| v1 test, tiled only | 245 + 143 | 0.709 | | | | | |
| v2 test, all | 613 + 613 | **0.624** | 0.563 | 0.616 | 0.295 | **0.224** | 0.298 / 0.226 |
| v2 test, not tiled | 472 + 472 | 0.647 | 0.579 | 0.640 | 0.362 | 0.278 | 0.366 / 0.280 |
| v2 test, tiled only | 141 + 141 | 0.552 | | | | | |

⁴ max(F1(map), F1(1 − map)) per image. It barely changes anything: TruFor's maps are not inverted.

By source (AUC from det; IoU averaged over forged images):

| source | v1 AUC | v1 IoU | v2 AUC | v2 IoU |
|---|---|---|---|---|
| CORD (PNG) | 0.501 | 0.028 | 0.494 | 0.019 |
| XFUND (PNG) | 0.684 | 0.024 | 0.608 | 0.023 |
| SROIE (JPEG) | 0.799 | 0.504 | 0.602 | 0.375 |
| WildReceipt (JPEG) | 0.882 | 0.517 | 0.806 | 0.401 |

- In v1, 25 of the 1453 images did not join `index.csv` by path. They are missing from the by-source table but are included in the main numbers.
- By generator (IoU over forged images): v1 gemini-nano 0.366 (727 images), v1 qwen-inpaint 0.142 (85), v2 GPT-Image-2 0.224.

#### Conclusions
- **v2 AUC 0.624 vs the paper's 0.599.** Close. The sets differ: ours is test only, with real paired negatives; the paper's is all 3066 + 3066. `v2_all_zero_shot` was not run (3–4 h on this GPU). The conclusion is the same either way: on GPT-Image-2, TruFor is barely above chance.
- **v1 AUC 0.694 vs the paper's 0.751; IoU 0.343 vs 0.358.** The IoU reproduces. The lower AUC is expected with verified-pair negatives: the official v1 authentics are a different JPEG decode (see the 2026-11-29 entry), which gives any detector a free global cue. The paper protocol (`--negatives authentic_official`) was not run.
- **TruFor works only on sources whose originals are JPEG.**
  - On CORD it is at chance (AUC 0.50, IoU 0.02). On XFUND the maps are useless (IoU 0.02).
  - On WildReceipt/SROIE it localizes reasonably (IoU 0.40–0.52).
  - Likely reason: in a JPEG original, the inpainted region breaks the 8×8 compression grid, and Noiseprint++ picks that up. A PNG original has no grid to break.
  - Two consequences. First, our model has to beat TruFor mainly on CORD/XFUND. Second, the "after JPEG" test is more than a degradation test: recompression can erase the main cue TruFor relies on.
- The v2 IoU target of the initial project plan (≥ 0.10) is already exceeded by TruFor zero-shot (0.224), and only thanks to the JPEG sources. **Suggestion: raise the v2 IoU target or report it per source.**
- The tiled-only v2 AUC (0.552) is lower than the non-tiled one (0.647). Taking the max over tiles makes large authentic images look forged.

#### Open questions (new)
10. Run TruFor on `v2_all_zero_shot` (3066 + 3066) and on v1 with `authentic_official`, to compare directly with the paper's protocol. That takes ~5 h on the laptop or ~1 h on a rented GPU.
11. Image score for tiled images: the max over tiles is biased by the tile count. Alternatives: the detection score of a downscaled whole image, or a top-k over the stitched map (`auc_map_topk` is already reported but comes out lower).
12. The TruFor 2× JPEG column is empty. It will be filled together with our model's degradation curve.

### 2026-12-03 — AIForge-Doc v1.0.1 released; we stay on v1.0.0 and take only its removal list

Machine: RunPod, RTX 4090 24 GB, torch 2.8.0+cu129, transformers 5.25.1.

**What happened.** On 2026-12-01 the authors released v1 **1.0.1** after an external integrity audit (`CHANGELOG.md`). In 1.0.1 every authentic file is renamed to `<new_id>.png` and paired with its own forgery. 91 v1.0.0 entries are removed and listed in `removed_in_v1.0.1.csv`. The HF hub `main` now serves 1.0.1 (3189 + 781 forgeries), so a fresh download no longer matches `data/splits.json` and `data/pairs.csv`.

**Decision.** Keep v1.0.0, pinned to HF revision `b8db5654e9be43b0afcc45f8d570daf8bef96d41` (`python src/download.py --only v1 --revision b8db5654… --target data/raw/aiforge_v1`). Splits, verified pairs and the TruFor baseline stay comparable. 1.0.1 is kept for reference in `data/raw/aiforge_v1.0.1/`.

**What we take from 1.0.1: only the removal list** (`src/apply_v1_errata.py`, recorded in `splits.json["v1_errata"]`). The splits are not rebuilt.
- A removed forgery leaves every split.
- Its verified negative leaves `authentic`, unless it is also the negative of a forgery that stays.
- Unverified and official lists are unchanged (zero-shot and ablation only).

| split | forged | `authentic` | removed forgeries by reason |
|---|---|---|---|
| train | 2407 → **2365** | 2089 → **2060** | original not recoverable 16, no-op 13, original differs outside the edit 9, duplicate file 4 |
| val | 262 → **255** | 227 → **224** | not recoverable 3, no-op 2, differs 1, duplicate 1 |
| test_v1 | 812 → **781** | 641 → **623** | **same receipt as a training page 12**, differs 10, not recoverable 5, duplicate 3, no-op 1 |
| test_v2 | 613 | 613 | — (v2 unchanged) |

11 removed entries were not in any of our splits. Our document split had already dropped them.

- **Our document matching missed 12 SROIE test receipts** that are duplicate scans of training pages under another file name. Open question 4 above warned about exactly this. They are now out of test_v1. v2 test has no such entries.
- 18 no-op forgeries (pixels identical to the original, label "forged") were in our train/val/test. They are gone now.

**TruFor zero-shot, recomputed** from the saved per-image scores (`src/recompute_trufor.py` → `results/trufor_zero_shot_{test_v1,test_v2}_v1errata.json`, no re-run). Sources now come from `metadata.jsonl` plus `pairs.csv`, so all images get one (25 v1 images were missing before).

| source | v1 AUC | v1 IoU | v2 AUC | v2 IoU |
|---|---|---|---|---|
| **all** | **0.694** (was 0.694) | **0.334** (was 0.343) | 0.624 | 0.224 |
| CORD | 0.501 | 0.028 | 0.494 | 0.019 |
| XFUND | 0.684 | 0.024 | 0.608 | 0.023 |
| SROIE | 0.815 | 0.492 | 0.602 | 0.375 |
| WildReceipt | 0.878 | 0.518 | 0.806 | 0.401 |
| CORD + XFUND (PNG) | 0.522 | 0.027 | 0.508 | 0.020 |

The removals barely move TruFor (v1 IoU −0.009). The conclusions of 2026-11-30 stand.

**Path check after the pinned download:** all paths in `splits.json` exist (forged images, masks, every negative list). `pairs.csv` has 7127 rows; 528 are `kind = none` (no verified negative), as on 2026-11-29.

**Eval speed-up** (`src/eval.py`). Image decoding moved to DataLoader workers; normalisation, window stitching and pixel metrics moved to the GPU. Outputs match the old code to ~1e-6. Val pass (489 images): 488 s → 98 s. JPEG re-compression now uses a per-image RNG seeded by path, so its qualities no longer depend on order (no JPEG results existed yet).


### 2026-12-04 — SegFormer-B2 (no SRM branch): first training, test results and sanity checks

Config `configs/segformer_b2.yaml`. MiT-B2 pretrained (`nvidia/mit-b2`) + SegFormer MLP decoder, `use_noise: false`. 512² patches at native resolution, mask-centred with p = 0.7. **No degradation augmentations** (planned as a separate step). BCE + soft Dice. AdamW: encoder lr 6e-5, decoder ×10, warmup 200 steps + cosine. Batch 16, fp16, 10 epochs × 276 steps. Seed 42. Train = 2365 forged + 2060 verified negatives. Best checkpoint by val AUC + pixel IoU = epoch 9 (val AUC 0.996, IoU 0.944). RTX 4090: 0.11 s/step, 9.2 GB. Training 0.29 h including validation after each epoch. Run by `scripts/run_pipeline.sh`. Per-source tables and the training curve are in `results/segformer_b2_summary.md`.

| set | images | AUC | AP | pixel F1 | pixel IoU | TruFor zero-shot AUC / IoU |
|---|---|---|---|---|---|---|
| test_v1 | 781 + 623 | **0.997** | 0.998 | 0.962 | **0.934** | 0.694 / 0.334 |
| test_v2 | 613 + 613 | **0.952** | 0.967 | 0.770 | **0.714** | 0.624 / 0.224 |
| test_v2, 1× JPEG | 613 + 613 | 0.568 | 0.598 | — | 0.027 | not run |
| test_v2, 2× JPEG | 613 + 613 | 0.563 | 0.585 | 0.024 | 0.018 | not run |

By source (AUC / IoU):

| source | test_v1 | test_v2 | test_v2 1× JPEG | test_v2 2× JPEG | TruFor test_v2 |
|---|---|---|---|---|---|
| CORD (PNG) | 1.000 / 0.924 | 1.000 / 0.907 | 0.575 / 0.042 | 0.557 / 0.024 | 0.494 / 0.019 |
| XFUND (PNG) | 0.978 / 0.884 | 0.968 / 0.820 | 0.539 / 0.011 | 0.525 / 0.005 | 0.608 / 0.023 |
| SROIE (JPEG) | 1.000 / 0.968 | 0.972 / 0.710 | 0.591 / 0.036 | 0.635 / 0.023 | 0.602 / 0.375 |
| WildReceipt (JPEG) | 1.000 / 0.936 | 0.919 / 0.538 | 0.571 / 0.019 | 0.564 / 0.016 | 0.806 / 0.401 |
| CORD + XFUND | 0.991 / 0.913 | 0.989 / 0.882 | 0.562 / 0.032 | 0.545 / 0.018 | 0.508 / 0.020 |

JPEG passes use qualities drawn from 60–95 with a per-image seed, the same for every model.

#### Sanity checks (the v1 numbers looked too good)

1. **Random weights** (`eval.py --random-init`: no checkpoint, no pretrained encoder): test_v1 AUC 0.494 / IoU 0.018, test_v2 AUC 0.500 / IoU 0.016 (`results/sanity_random_init_test_*.json`). The evaluation code does not produce a high score by itself. The one outlier is SROIE v1, at 0.641 with a random net. It has an unbalanced 159 + 61 and only measures what the top-k of a random map does with page content. It is irrelevant to the trained model.
2. **No overlap, no mask input.**
   - Paths: test_v1 and test_v2 share 0 paths with train/val.
   - File contents (sha256 of every file): 0 of 781 + 623 (v1) and 0 of 613 + 613 (v2) test files are byte-identical to a train/val file. Train ∩ val is 0 as well.
   - Masks: no mask file is among the training inputs. In the code, the model only gets `read_rgb(path)` (`PatchDataset` → `b["image"]`). The mask goes only into the loss and, in eval, into the metrics after the prediction.
   - Not re-checked here: near-duplicates at another resolution. Those are what the pixel-based document split is for, and v1.0.1 found 12 that it missed (removed on 2026-12-03).
3. **False positives on authentic images** (`results/segformer_b2_false_positives.json`).
   - Image score > 0.5: test_v1 1.1% (TPR 94.5%), test_v2 1.3% (TPR 80.4%).
   - TPR at 5% FPR: v1 0.997, v2 0.891.
   - Median score: 0.00 for authentics, 1.00 for forgeries.
   - FPR by source on v2: CORD 0.5%, XFUND 1.2%, SROIE 1.5%, WildReceipt 1.9%.
4. **10 example predictions** in `results/figures/segformer_b2/` (`index.json` says why each was picked).
   - Per v2 source, the image with the median IoU: CORD 1.00 / XFUND 0.90 / SROIE / WildReceipt. Also the worst image for CORD, XFUND and WildReceipt, one typical v1 image, and the two highest-scoring authentics.
   - The masks sit on the edited field. The XFUND median case has IoU 0.90 but image score only 0.37: the map is right, the confidence is low.
   - The top v1 false positive is a SROIE scan. The model fires on the printed number "3180404" at the top. It looks like a digital overlay on the scan, i.e. "clean rendered text" just like an edit.
5. **JPEG re-compression (test_v2):**
   - Clean: AUC 0.952, IoU 0.714.
   - After 1×: AUC 0.568, IoU 0.027.
   - After 2×: AUC 0.563, IoU 0.018.
   - At threshold 0.5 the TPR goes 0.80 → 0.05 after 2× JPEG; the FPR stays ~1%. The model simply stops seeing the edit.

#### Conclusions
- **Decision point of 2026-12-04 (initial project plan): passed by a wide margin.**
  - Clean test_v2: AUC 0.952 vs TruFor 0.624.
  - CORD + XFUND: IoU 0.882 vs TruFor 0.020.
  - The sanity checks found neither leakage nor a bug in the evaluation, so the clean numbers look real.
- **But the model relies on a fragile low-level trace.** A single JPEG pass at q 60–95 brings it to chance (AUC 0.57, IoU 0.03). This is on every source, including CORD/XFUND, where clean IoU is ~0.9.
  - Likely explanation (not yet tested): the edited region carries the generator's/compositor's own high-frequency statistics. This is the same kind of artefact on both generators, which would also explain the transfer to GPT-Image-2. JPEG wipes it out.
  - Without re-compression robustness the result does not answer the "messenger" half of the research question.
- **The v1 numbers (0.997 / 0.934) are plausible for a seen generator with verified pairs.** The negatives differ from the forgeries only inside the field, so the task is purely local, and that trace is easy to see when the image is never re-compressed.
- **Next:** the run with degradation augmentations (1–3 JPEG passes at q 60–95, downscale, blur; `data.degrade: true`) moves up in priority. It is the main candidate for fixing robustness, and the main-table column "after 2× JPEG" (now 0.563) is the number to watch. The SRM branch and the ablations come after that.
- Open: the image score (top-0.1% mean) is low on small, correctly found fields (the XFUND example). Calibrate it, or compare it with the max, once the augmented model exists.


### 2026-12-07 — Degradation augmentations, TruFor after JPEG, unverified-negatives ablation, SRM

Machine: RunPod, RTX 4090 24 GB, torch 2.8.0+cu129 (new pod).

**TruFor on this pod.** Code re-cloned at ae54475. The weights server (www.grip.unina.it) was unreachable from the pod, so the author uploaded `trufor.pth.tar` from the same `TruFor_weights.zip` (archive MD5 7bee48f3…) used on 2026-11-30; sha256 of the .pth.tar: `ac1d90e3…78c7844`, checkpoint epoch 81. Check against the saved per-image scores of 2026-11-30 on 7 test_v2 images (4 forged, 2 authentic, 1 tiled forged): |Δdet| ≤ 0.005, |ΔIoU| ≤ 0.004. The old run was on an RTX 4050 with torch 2.15.0+cu134, so small numeric differences are expected; the clean TruFor reference stays the 2026-11-30 run (no clean re-run on the 4090).

The series runs in tmux (`scripts/run_series.sh`), steps one after another; each step writes its section below and is committed on its own:
1. SegFormer-B2 + degradation augmentations (`configs/segformer_b2_aug.yaml`: as `segformer_b2.yaml`, but `data.degrade: true`): 1–3 JPEG passes at q 60–95 (p 0.7), downscale 0.5–0.99 + upscale (p 0.3), Gaussian blur σ 0.1–0.8 (p 0.2), applied on a 528² window, then a random 512² crop, so the JPEG grid is not aligned to the patch. Eval: test_v1 and test_v2, clean and after 1/2/3 JPEG.
2. TruFor zero-shot on test_v2 after 1× and 2× JPEG, with the same per-image JPEG qualities as our models (`eval_trufor.py --jpeg n`).
3. Ablation: SegFormer-B2 without augmentations, trained **and selected on val** with `authentic_unverified` negatives (v1 authentic files, other JPEG decode for SROIE/WildReceipt) instead of verified pairs (`configs/segformer_b2_unverified.yaml`). Evaluated with verified negatives and with unverified ones (`test_v1.authentic_official`, `test_v2.authentic_v1_proxy`). The 2026-12-04 model is evaluated on the same unverified negatives for comparison. Question: does the model learn the decoder shortcut (open question 8 of 2026-11-29)?
4. SegFormer-B2 + SRM + degradation augmentations (`configs/segformer_b2_srm_aug.yaml`), only if steps 1–3 took less than 2.5 h.

Code changes: `data.negatives` / `data.val_negatives` in the config (train.py); `eval_trufor.py --jpeg`; `update_results.py` writes every JPEG level and the log sections; `by_source.py` takes the source of an unverified authentic from its file name (they are not in `pairs.csv`).


#### Run 1 of the series: failed in step 1 (epoch 7 of 10), not a model problem

- 18:01–18:17. Training ran normally: 0.10 s/step, 9.2 GB. The augmentations do not slow the loader.
- Val on clean images, epochs 0–6:

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| train loss | 0.893 | 0.350 | 0.238 | 0.225 | 0.206 | 0.184 | 0.162 |
| val AUC | 0.950 | 0.969 | 0.977 | 0.966 | 0.978 | 0.980 | 0.981 |
| val IoU | 0.520 | 0.693 | 0.792 | 0.770 | 0.827 | 0.844 | 0.857 |

  Without augmentations (2026-12-04), epoch 6 was at val AUC 0.998 / IoU 0.94. So the augmented model costs some clean accuracy, as expected; the JPEG test decides whether it pays off.
- **Cause of the crash:** at the end of epoch 7, transformers (through the installed `kernels` package) tried to load the hub kernel `kernels-community/activation` from the HF Hub. The Hub answered 429 Too Many Requests, the publisher trust check failed, and a `ValueError` killed `train.py`. The model code was fine: a network dependency at run time.
- **Fix** (committed with this note): `export USE_HUB_KERNELS=NO` in `scripts/run_series.sh`. The plain PyTorch layers are used, as in the 2026-12-04 run.
- `RESUME=<config name>` continues a step from its `last.pt`.
- State on `/workspace`: `checkpoints/segformer_b2_aug/last.pt` = epoch 6 and `best.pt` = epoch 6. Next run: `RESUME=segformer_b2_aug bash scripts/run_series.sh`. It continues from epoch 7 and then runs steps 2–4 as planned.
- The pod was stopped by the pipeline, as the series rule says for any error. Log tail: `results/series_20261207_failure_*.log`.

#### 1. SegFormer-B2 + degradation augmentations

Config `configs/segformer_b2_aug.yaml`: backbone nvidia/mit-b2, SRM branch off, degradation augmentations on, train negatives `authentic` (verified pairs), val negatives `authentic`. 10 epochs, seed 42. Best checkpoint by val auc+iou = epoch 6 (val AUC 0.981, IoU 0.857). Test negatives: verified pairs (`authentic`) unless the set name says otherwise. JPEG passes: q 60–95 with a per-image seed, the same for every model.
Per-image scores and the training curve: `results/segformer_b2_aug_*`, `results/segformer_b2_aug_summary.md`.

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

#### 2. TruFor zero-shot after JPEG re-compression

TruFor zero-shot (official weights, same tiling as on 2026-11-30), test_v2 with verified negatives, re-compressed with the same per-image JPEG qualities as our models (`eval_trufor.py --jpeg n`, seed 0). AUC from TruFor's detection score, IoU at 0.5. Clean row = the 2026-12-03 numbers. 1×: 12 min, tiled 123 + 123; 2×: 12 min, tiled 123 + 123.

| set | images | AUC | AP | pixel F1 | pixel IoU |
|---|---|---|---|---|---|
| test_v2 clean | 613 + 613 | 0.624 | 0.563 | 0.295 | 0.224 |
| test_v2 1× JPEG | 613 + 613 | 0.523 | 0.509 | 0.064 | 0.045 |
| test_v2 2× JPEG | 613 + 613 | 0.509 | 0.507 | 0.030 | 0.019 |

By source (AUC / IoU):

| source | test_v2 clean | test_v2 1× JPEG | test_v2 2× JPEG |
|---|---|---|---|
| CORD (PNG) | 0.494 / 0.019 | 0.505 / 0.005 | 0.506 / 0.004 |
| XFUND (PNG) | 0.608 / 0.023 | 0.513 / 0.003 | 0.505 / 0.002 |
| SROIE (JPEG) | 0.602 / 0.375 | 0.503 / 0.072 | 0.503 / 0.036 |
| WildReceipt (JPEG) | 0.806 / 0.401 | 0.562 / 0.081 | 0.527 / 0.032 |
| CORD + XFUND | 0.508 / 0.020 | 0.504 / 0.004 | 0.502 / 0.003 |

#### 4. SegFormer-B2 + SRM + degradation augmentations

Config `configs/segformer_b2_srm_aug.yaml`: backbone nvidia/mit-b2, SRM branch on, degradation augmentations on, train negatives `authentic` (verified pairs), val negatives `authentic`. 10 epochs, seed 42. Best checkpoint by val auc+iou = epoch 9 (val AUC 0.986, IoU 0.861). Test negatives: verified pairs (`authentic`) unless the set name says otherwise. JPEG passes: q 60–95 with a per-image seed, the same for every model.
Per-image scores and the training curve: `results/segformer_b2_srm_aug_*`, `results/segformer_b2_srm_aug_summary.md`.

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

Run after the series by scripts/run_srm.sh (the series skips this step by its time limit, or crashed in it).

#### Run 2 of the series: where and why it stopped (diagnosis of 2026-12-08)

Times in UTC (Yerevan = UTC+4). Sources: `/workspace/logs/series_20261207/{pipeline.out,pipeline.log,finish.log,srm.out,trufor_test_v2_jpeg*.log}`.

| time | event |
|---|---|
| 18:38 | run 2 starts (`RESUME=segformer_b2_aug`) |
| 18:55 | step 1 done, **pushed** (`ab6f2b4`) |
| 18:55–19:21 | step 2, TruFor 1× JPEG (697 s) and 2× JPEG (709 s): **finished normally** |
| 19:23 | step 2 results written and committed locally (`963c920`); `git push` starts |
| 19:23–22:00 | **`git push` hangs for 2 h 37 min** waiting for credentials |
| 22:00–22:02 | push fails 5 times (`Missing or invalid credentials`, `ECONNREFUSED /tmp/vscode-git-….sock`); `set -e` ends the series in step 2 |
| 22:02–22:14 | 600 s wait for `notes_done`; `finish_run.sh` commits the error log (`35965b9`), push not verified; `keep_pod` set → pod left up |
| 22:14–22:37 | `run_srm.sh` trains and evaluates SRM (step 4) normally, commits it locally (`10200c3`); push fails |
| 22:38–22:40 | `finish_run.sh` commits a second error log (`4fc7b28`), push fails, **stops the pod via API v2 (HTTP 200, EXITED) at 22:40:29**, 4.0 h after the start |

- **Cause.** Git got its GitHub credentials only through the VS Code askpass helper (`GIT_ASKPASS` → IPC socket of the VS Code window). The tmux session had inherited these variables. When the VS Code connection to the pod dropped after 18:55, the first askpass request at 19:23 hung on the dead socket until it timed out (`socket hang up`), and every later request was refused. The push had no timeout, and git had no other credential source. Neither the models nor TruFor were at fault: TruFor 2× JPEG took 12 min, like 1×.
- **Not run:** only step 3 (unverified-negatives ablation). The series stopped before it, and `run_srm.sh` covers only step 4.
- **Why GitHub shows only step 1:** commits `963c920` (TruFor after JPEG), `35965b9` (error log), `10200c3` (SRM) and `4fc7b28` (error log) were made, but they stayed in the local repo on the `/workspace` volume. origin stayed at `ab6f2b4`. Both error logs exist; they were not pushed either. They are pushed with this note, and nothing is recomputed: TruFor after 1×/2× JPEG and SRM + aug (sections 2 and 4 above) are final.
- **The pod stop was intended:** `finish_run.sh` stops the pod after any failure.
- **Fixes for the next series (`scripts/run_series_20261208.sh`):**
  - The GitHub credential is cached in memory by `git credential-cache` (10 h), filled once from an interactive push. The series unsets `GIT_ASKPASS` / `VSCODE_GIT_*` and sets `GIT_TERMINAL_PROMPT=0`, so a missing credential fails in seconds instead of hanging.
  - Every `git push` / `git fetch` runs under `timeout 120`.
  - Every step has its own time limit (`timeout`). A failed or timed-out step is written to results.md and the series goes on to the next step.

#### Series 2026-12-08, step b: failed (exit 125)

2026-12-08 18:27 UTC, after 0 min. Log: /workspace/logs/series_20261208/ (tail in results/series_20261208_failure_*.log).

#### Series 2026-12-08, step c: failed (exit 125)

2026-12-08 18:28 UTC, after 0 min. Log: /workspace/logs/series_20261208/ (tail in results/series_20261208_failure_*.log).

#### Series 2026-12-08, step d: failed (exit 125)

2026-12-08 18:28 UTC, after 0 min. Log: /workspace/logs/series_20261208/ (tail in results/series_20261208_failure_*.log).

#### Series 2026-12-08, run 1: diagnosis

- **Cause.** All three steps failed within a second with exit 125: GNU `timeout` takes one number with one suffix, so the limits `2h30m` / `1h30m` were rejected (`invalid time interval`). Nothing was trained or evaluated. Step a was skipped correctly (already done). The pushes and the pod stop (API v2, HTTP 200) worked.
- **Fix.** Limits are now `150m` / `90m` (checked with `bash -n` and `timeout 1m true`). `STEPS` selects the steps. Git credentials now come from `gh auth git-credential`; a dry-run push works with VS Code askpass switched off.
- **Run 2:** only steps b (unverified-negatives ablation) and d (ensemble). Steps a and c are already in this file.

#### Ablation: unverified negatives instead of verified pairs (no augmentations)

Config `configs/segformer_b2_unverified.yaml`: backbone nvidia/mit-b2, SRM branch off, degradation augmentations off, train negatives `authentic_unverified`, val negatives `authentic_unverified`. 10 epochs, seed 42. Best checkpoint by val auc+iou = epoch 9 (val AUC 0.995, IoU 0.948). Test negatives: verified pairs (`authentic`) unless the set name says otherwise. JPEG passes: q 60–95 with a per-image seed, the same for every model.
Per-image scores and the training curve: `results/segformer_b2_unverified_*`, `results/segformer_b2_unverified_summary.md`.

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

¹ baseline = SegFormer-B2 of 2026-12-04 (verified pairs), evaluated on the same unverified negatives.

#### Ensemble of SegFormer-B2 and SegFormer-B2 + aug (max of maps / max of scores)

Model a = `/workspace/checkpoints/segformer_b2/best.pt`, model b = `/workspace/checkpoints/segformer_b2_aug/best.pt`, no retraining. Ensemble map = pixel-wise max of the two probability maps (same sliding window as eval.py). Image score: **max of maps** = top-0.1% mean of the max map; **max of scores** = max of the two models' own scores. Pixel F1 / IoU are from the max map at 0.5 in both variants, so they differ only in AUC / AP. Test negatives: verified pairs; JPEG passes: q 60–95 with the same per-image seed as eval.py. Per-image scores: `results/ensemble_b2_b2aug_*_per_image.csv`.

**max of maps**

| set | images | AUC | AP | pixel F1 | pixel IoU |
|---|---|---|---|---|---|
| test_v1 clean | 781 + 623 | 0.994 | 0.996 | 0.946 | 0.907 |
| test_v1 1× JPEG | 781 + 623 | 0.970 | 0.982 | 0.827 | 0.767 |
| test_v1 2× JPEG | 781 + 623 | 0.964 | 0.978 | 0.812 | 0.749 |
| test_v1 3× JPEG | 781 + 623 | 0.964 | 0.978 | 0.805 | 0.740 |
| test_v2 clean | 613 + 613 | 0.933 | 0.952 | 0.759 | 0.696 |
| test_v2 1× JPEG | 613 + 613 | 0.711 | 0.757 | 0.280 | 0.243 |
| test_v2 2× JPEG | 613 + 613 | 0.695 | 0.742 | 0.252 | 0.216 |
| test_v2 3× JPEG | 613 + 613 | 0.690 | 0.735 | 0.243 | 0.207 |

By source (AUC / IoU):

| source | test_v1 clean | test_v1 1× JPEG | test_v1 2× JPEG | test_v1 3× JPEG | test_v2 clean | test_v2 1× JPEG | test_v2 2× JPEG | test_v2 3× JPEG |
|---|---|---|---|---|---|---|---|---|
| CORD (PNG) | 1.000 / 0.908 | 0.958 / 0.719 | 0.938 / 0.700 | 0.937 / 0.688 | 1.000 / 0.888 | 0.833 / 0.358 | 0.805 / 0.326 | 0.806 / 0.313 |
| XFUND (PNG) | 0.907 / 0.816 | 0.832 / 0.530 | 0.821 / 0.506 | 0.800 / 0.490 | 0.898 / 0.749 | 0.736 / 0.380 | 0.697 / 0.319 | 0.705 / 0.291 |
| SROIE (JPEG) | 1.000 / 0.947 | 0.989 / 0.858 | 0.990 / 0.842 | 0.990 / 0.840 | 0.972 / 0.707 | 0.771 / 0.351 | 0.742 / 0.315 | 0.756 / 0.303 |
| WildReceipt (JPEG) | 1.000 / 0.910 | 0.991 / 0.811 | 0.991 / 0.794 | 0.992 / 0.787 | 0.878 / 0.534 | 0.612 / 0.088 | 0.606 / 0.078 | 0.591 / 0.078 |
| CORD + XFUND | 0.984 / 0.881 | 0.934 / 0.663 | 0.913 / 0.643 | 0.909 / 0.630 | 0.981 / 0.847 | 0.809 / 0.365 | 0.781 / 0.324 | 0.782 / 0.306 |

**max of scores**

| set | images | AUC | AP | pixel F1 | pixel IoU |
|---|---|---|---|---|---|
| test_v1 clean | 781 + 623 | 0.994 | 0.995 | 0.946 | 0.907 |
| test_v1 1× JPEG | 781 + 623 | 0.970 | 0.982 | 0.827 | 0.767 |
| test_v1 2× JPEG | 781 + 623 | 0.963 | 0.978 | 0.812 | 0.749 |
| test_v1 3× JPEG | 781 + 623 | 0.964 | 0.978 | 0.805 | 0.740 |
| test_v2 clean | 613 + 613 | 0.932 | 0.952 | 0.759 | 0.696 |
| test_v2 1× JPEG | 613 + 613 | 0.711 | 0.757 | 0.280 | 0.243 |
| test_v2 2× JPEG | 613 + 613 | 0.694 | 0.741 | 0.252 | 0.216 |
| test_v2 3× JPEG | 613 + 613 | 0.690 | 0.735 | 0.243 | 0.207 |

By source (AUC / IoU):

| source | test_v1 clean | test_v1 1× JPEG | test_v1 2× JPEG | test_v1 3× JPEG | test_v2 clean | test_v2 1× JPEG | test_v2 2× JPEG | test_v2 3× JPEG |
|---|---|---|---|---|---|---|---|---|
| CORD (PNG) | 1.000 / 0.908 | 0.958 / 0.719 | 0.937 / 0.700 | 0.936 / 0.688 | 1.000 / 0.888 | 0.834 / 0.358 | 0.805 / 0.326 | 0.806 / 0.313 |
| XFUND (PNG) | 0.905 / 0.816 | 0.834 / 0.530 | 0.820 / 0.506 | 0.800 / 0.490 | 0.896 / 0.749 | 0.738 / 0.380 | 0.697 / 0.319 | 0.704 / 0.291 |
| SROIE (JPEG) | 1.000 / 0.947 | 0.989 / 0.858 | 0.990 / 0.842 | 0.990 / 0.840 | 0.970 / 0.707 | 0.769 / 0.351 | 0.737 / 0.315 | 0.758 / 0.303 |
| WildReceipt (JPEG) | 1.000 / 0.910 | 0.991 / 0.811 | 0.991 / 0.794 | 0.992 / 0.787 | 0.877 / 0.534 | 0.611 / 0.088 | 0.607 / 0.078 | 0.591 / 0.078 |
| CORD + XFUND | 0.984 / 0.881 | 0.935 / 0.663 | 0.912 / 0.643 | 0.908 / 0.630 | 0.981 / 0.847 | 0.809 / 0.365 | 0.781 / 0.324 | 0.782 / 0.306 |

Single models on the same pass (check against their eval.py runs; AUC / IoU):

| set | model a | model b |
|---|---|---|
| test_v1 clean | 0.997 / 0.934 | 0.985 / 0.846 |
| test_v1 1× JPEG | 0.914 / 0.395 | 0.969 / 0.770 |
| test_v1 2× JPEG | 0.883 / 0.290 | 0.964 / 0.753 |
| test_v1 3× JPEG | 0.874 / 0.229 | 0.965 / 0.745 |
| test_v2 clean | 0.952 / 0.714 | 0.813 / 0.417 |
| test_v2 1× JPEG | 0.568 / 0.027 | 0.711 / 0.237 |
| test_v2 2× JPEG | 0.563 / 0.018 | 0.698 / 0.212 |
| test_v2 3× JPEG | 0.546 / 0.011 | 0.693 / 0.204 |


### 2026-12-10 — Final materials and WildReceipt error analysis

No training and no new evaluation runs: everything comes from the saved per-image CSVs, except the example figures (ensemble inference on 17 test_v2 images, 1.5 min on the 4090; the recomputed IoUs match the saved CSVs exactly). Scripts: `src/final_report.py` (tables, figures, error analysis), `src/final_examples.py` (examples). Output in `results/final/`:

- `main_table.md` / `.csv`: TruFor zero-shot, SegFormer-B2, B2 + aug, B2 + SRM + aug, ensemble × test_v1 / test_v2 × clean / 1 / 2 / 3 JPEG passes (AUC / IoU). B2 and B2 + aug at every JPEG level come from the ensemble pass, which re-runs both models with the same per-image qualities. TruFor exists only for test_v1 clean and test_v2 clean / 1× / 2× (not run: test_v1 after JPEG, test_v2 3×). TruFor test_v1 is restricted to the same 781 + 623 images (0.694 / 0.334).
- `degradation_test_v2.png`: AUC and IoU on test_v2 vs number of JPEG passes.
- `by_source_test_v2.png`: IoU on test_v2 by source, clean and after 2× JPEG (TruFor, B2, B2 + aug, ensemble).
- `ablation_unverified.md`: the unverified-negatives ablation in one table. Verified and unverified negatives give the same model (±0.01 AUC, ±0.006 IoU on every test set, including the unverified test negatives). The decoder shortcut was not learned.
- `error_analysis.md` + `err_*.png/.csv`: WildReceipt error analysis, for model B (= B2 + aug) and the ensemble, clean and after 2× JPEG.
- `examples/`: ensemble on test_v2, best / median / worst clean IoU per source plus 5 more of the worst WildReceipt cases, each clean and after 2× JPEG (`index.json` says why each was picked).

Key numbers of the error analysis (test_v2 unless stated; B / ensemble):

| | B | ensemble |
|---|---|---|
| WildReceipt IoU, clean / 2× JPEG | 0.141 / 0.073 | 0.534 / 0.078 |
| WildReceipt IoU by bbox height <15 / 20–30 / ≥45 px, clean | 0.01 / 0.20 / 0.69 | 0.16 / 0.78 / 0.92 |
| WildReceipt: IoU < 0.1 with score < 0.5 (missed) / with score ≥ 0.5 (flagged, wrong place), clean | 74% / 3% | 26% / 2% |
| same, after 2× JPEG | 84% / 5% | 82% / 6% |
| WildReceipt test_v1, bbox height < 15 px, clean | 0.81 | 0.85 |
| WildReceipt test_v1 raw → size-matched to v2 → test_v2, clean | 0.864 → 0.847 → 0.141 | 0.910 → 0.899 → 0.533 |
| Same spec (same document, field and new value; Gemini in v1 vs GPT-Image-2 in v2), WildReceipt, 46 pairs, clean | 0.858 vs 0.147 | 0.907 vs 0.477 |
| TruFor, WildReceipt, bbox height < 15 / 15–20 px, clean | 0.20 / 0.35 | (ensemble 0.16 / 0.55) |

#### Conclusion of the error analysis

WildReceipt is the weakest source on test_v2 because of the generator, with field size as an amplifier. Size by itself is not the cause: on test_v1 (Gemini) the same models localise WildReceipt fields under 15 px with IoU 0.81–0.85, matching the v1 set to the v2 size distribution explains only 1–3% of the v1–v2 gap, and on 46 identical WildReceipt specs (same receipt, field and new value) B drops from 0.86 to 0.15 when the edit is made by GPT-Image-2. Within test_v2, however, IoU rises steeply with field height and image resolution (ensemble, clean: 0.16 below 15 px, 0.78 at 20–30 px, 0.92 at ≥45 px; Spearman ρ = +0.81), and WildReceipt has the smallest fields and images of all sources (median 18 px, 0.15 MP). So the unseen generator's trace is weaker and needs more pixels to be seen. The failures are almost always misses, not misplaced masks: only 2–6% of WildReceipt forgeries are flagged (score ≥ 0.5) with the field in the wrong place, against 26–84% that are missed outright, and a clean flagged document has its field localised (IoU ≥ 0.1) in 90% (B) and 97% (ensemble) of cases. The augmented model B pays for its JPEG robustness on exactly these cases (clean WildReceipt IoU 0.14 vs 0.54 for plain B2), which is why the ensemble keeps the plain model; after 2× JPEG both are at ~0.08, while the size-matched v1 level stays at 0.79. TruFor, which reads the JPEG grid rather than the generator's trace, beats the ensemble only on the smallest WildReceipt fields (< 15 px: 0.20 vs 0.16), and it collapses after JPEG re-compression as well (0.03).

### 2026-12-13 — Gradio demo, inference time, bootstrap confidence intervals

**Demo** (`app/app.py`, run instructions in README). Ensemble of model A = SegFormer-B2 (`models/segformer_b2.pt`) and model B = B2 + aug (`models/segformer_b2_aug.pt`), with the inference functions of `src/eval.py` imported, not re-implemented: sliding window 512 / stride 384, pixel-wise max of the two maps, image score = top-0.1% mean, threshold 0.5. Optional 0–3 JPEG passes at a fixed quality (60–95, default 75) before inference; the re-compressed image is what is shown. The upload reaches the model as the original file (Gradio `type="filepath"`, no re-encoding), and the output images are PNG (Gradio's default WebP is lossy). Checkpoints are the RunPod `best.pt` files (sha256 in `scripts/download_weights.py`), published as assets of GitHub release v1.0.

Check on the 4 demo examples (`demo/examples/`, all test_v2), RTX 4050 laptop, fp16 autocast as in eval.py; "2× eval" = the per-image qualities of eval.py (seed 0), "2× q75" = the demo default:

| example | clean: score / IoU | 2× eval: score / IoU | 2× q75: score / IoU | saved in results/final (clean → 2×) |
|---|---|---|---|---|
| CORD 000000142 (best CORD) | 1.000 / 0.982 | 0.704 / 0.592 | 0.384 / 0.000 | 1.0 / 0.982 → 0.704 / 0.593 |
| WildReceipt 000000365 (median, = examples/10_*) | 1.000 / 0.703 | 0.001 / 0.000 | 0.000 / 0.000 | 1.0 / 0.703 → 0.001 / 0.0 |
| WildReceipt 000000404 (worst) | 0.002 / 0.000 | 0.002 / 0.000 | 0.002 / 0.000 | 0.002 / 0.0 → 0.002 / 0.0 |
| WildReceipt authentic 000000365 (verified pair of the median one) | 0.000 | 0.000 | 0.000 | 0.00046 (clean) |

All match the saved per-image CSVs. On CPU (fp32) the numbers agree to ±0.004 IoU. Note that the CORD example keeps its field after 2 passes at q 85 / 81 (the eval.py draw) but loses it after 2 passes at q 75: the JPEG robustness depends strongly on the quality, which the demo slider shows.

**Inference time per image** (both models + max, without model loading; median of 3 runs on GPU after warm-up, 1 run on CPU):

| image | RTX 4050 laptop (6 GB), fp16 | Core Ultra 9 185H, 16 threads, fp32 |
|---|---|---|
| WildReceipt, 338×450 (0.15 MP, 1 window) | 0.17 s | 1.3 s |
| WildReceipt, 360×749 (0.27 MP, 2 windows) | 0.17–0.23 s | 2.3 s |
| CORD, 1152×1728 (2.0 MP) | 1.0 s | 15 s |
| CORD, 3024×4032 (12.2 MP) | 6.0 s | 61 s |

Loading both checkpoints: 3–4 s. Through the Gradio UI the first request adds ~1.5 s (warm-up).

**Bootstrap** (`src/bootstrap.py` → `results/final/bootstrap.md`, `bootstrap_ci.csv`; CI columns in `main_table.md`). Paired bootstrap over test documents (doc_id from the pixel-based grouping, 772 documents in test_v1, 611 in test_v2), 1000 resamples, seed 0; a document enters with all its images (forgery and verified negative together). From the saved per-image CSVs, no inference. Key intervals (95%):

| | clean | 2× JPEG |
|---|---|---|
| test_v2 AUC, ensemble | 0.933 [0.916, 0.945] | 0.695 [0.672, 0.718] |
| test_v2 AUC, B | 0.813 [0.792, 0.832] | 0.698 [0.675, 0.720] |
| test_v2 IoU, ensemble | 0.696 [0.670, 0.719] | 0.216 [0.190, 0.242] |
| test_v2 IoU, B | 0.417 [0.384, 0.448] | 0.212 [0.187, 0.238] |
| test_v2 B − TruFor, ΔAUC / ΔIoU | +0.189 [0.159, 0.217] / +0.193 [0.150, 0.237] | +0.189 [0.164, 0.213] / +0.193 [0.167, 0.219] |
| test_v2 ensemble − B, ΔAUC / ΔIoU | +0.120 [0.103, 0.137] / +0.279 [0.252, 0.303] | −0.003 [−0.009, 0.003] / +0.004 [0.000, 0.009] |
| test_v2 A − B, ΔAUC / ΔIoU | +0.139 [0.121, 0.158] / +0.297 [0.270, 0.321] | −0.134 [−0.163, −0.105] / −0.194 [−0.219, −0.167] |
| test_v1 ensemble − B, ΔAUC / ΔIoU | +0.009 [0.005, 0.015] / +0.061 [0.050, 0.072] | −0.000 [−0.002, 0.001] / −0.004 [−0.007, −0.002] |

Reading: B beats TruFor on test_v2 with intervals far from zero, clean and after 2× JPEG. After 2× JPEG the ensemble is indistinguishable from B (AUC interval contains 0; IoU differs by under 0.01), so its gain is on clean images only; the plain model A is clearly worse than B after JPEG. Test-set noise on test_v2 is about ±0.02 AUC and ±0.03 IoU.

**Not estimated: the spread over training seeds.** Every model was trained once (one run, seed 42), so the intervals cover the test sample only; a second seed could move the numbers by as much or more, especially after JPEG. Differences between models that are below ~0.03 (e.g. the AUC of B vs B2 + SRM + aug after 2× JPEG, 0.698 vs 0.692) should not be read as a ranking.

**Also fixed today.** `src/final_examples.py`: the third panel is titled "model prediction (heatmap)" and the figure title says "green contour = true forged field", so the contour is not mistaken for a prediction; figures regenerated on the laptop (IoU equal to the saved CSVs within 0.005, fp16 on another GPU). `src/final_report.py` and `src/final_examples.py` now write their text files as UTF-8 (on Windows the default encoding garbled "×" and "–").

**Clean-clone check (2026-12-13).** Fresh `git clone` into an empty folder, new Python 3.12 venv, README followed step by step on the laptop: `pip install` (torch cu134 + requirements, ~20 min, mostly the 2.2 GB torch wheel), `scripts/download_weights.py` (both checkpoints from release v1.0, sha256 ok; private repository, token taken from the GitHub CLI), demo with an empty Hugging Face cache (all 4 examples give the scores above), `eval.py --limit 40 --jpeg 0 2` (2 min), `eval_ensemble.py --limit 20` (scores within 0.003 and IoU within 0.002 of the saved per-image CSVs), `final_report.py` and `bootstrap.py` (all markdown/CSV outputs identical to git; only PNG bytes differ). Not done literally: the dataset download, because this machine has no HF token and the data is ~20 GB. `download.py` without a token stops with the expected message, the Google Drive link answers with the "Download anyway" page the README describes, and the evaluation used the local copies of the same pinned revisions (v1 `b8db565`, v2 `6c9f740`, v2 package sha256 `e546e32e…`). README additions from the check: venv activation in PowerShell / Git Bash, the harmless symlink warning of `huggingface_hub` on Windows, the run time of the quick evaluation.

### 2026-12-14 — Demo redesign: verdict wording, error rates, reliability warnings

The working demo before this change is tagged `demo-working`. Models and inference unchanged (functions of `src/eval.py`).

**Error rates of the ensemble at threshold 0.5** (shown under the verdict), from `results/ensemble_b2_b2aug_test_v2_jpeg*_per_image.csv`; FNR = share of forgeries with score < 0.5, FPR = share of verified authentic images with score ≥ 0.5:

| test_v2, ensemble | forged / authentic | FNR clean | FPR clean | FNR 2× JPEG | FPR 2× JPEG |
|---|---|---|---|---|---|
| all | 613 / 613 | **18.8%** | **5.2%** | 67.4% | 4.9% |
| CORD | 197 / 197 | 0.0% | 3.0% | 50.8% | 3.0% |
| XFUND | 83 / 83 | 49.4% | 8.4% | 72.3% | 9.6% |
| SROIE | 66 / 66 | 7.6% | 10.6% | 51.5% | 7.6% |
| WildReceipt | 267 / 267 | 25.8% | 4.5% | 82.0% | 4.1% |

The line in the demo: "On test v2 at this threshold 19% of forgeries are missed (WildReceipt 26%), false alarms 5%". XFUND has the highest clean miss rate (49%), but of its 41 missed forgeries 85% are still localised with IoU ≥ 0.5; their scores are low rather than zero (median 0.27, max 0.47; the best XFUND example has IoU 0.96 at score 0.38). So on XFUND the image score is under-confident while the mask is right: a calibration problem rather than a localisation one.

**Demo examples 2 and 4 (the TAVERNE DU PASSAGE receipt) checked.** `wildreceipt_forged_median_v2_000000365.png` is v2 test forgery 000000365 (WildReceipt, field `Telephone_key`, "…de12è24heures" → "…de94è24heures"); `wildreceipt_authentic_v2_000000365.png` is its verified pair from `data/pairs.csv`. Same size (338×450), identical to the forgery outside the mask pixel for pixel (max difference 0), 92% of the 2576 mask pixels changed. Clean ensemble score of the forgery 1.000 (IoU 0.70), of the authentic 0.000, as in the report. True masks of all four examples are now in `demo/examples/*_mask.png` (all-zero for the authentic one).

Demo check (Chrome 1920×1080, `HF_HUB_OFFLINE=1`, screenshots `results/final/demo_*.png`), ensemble score / IoU with the true field:

| example | clean | 2× JPEG q85 | 2× JPEG q75 |
|---|---|---|---|
| CORD forgery (found) | 1.000 / 0.98 | 0.721 / 0.53 | 0.384 / 0.00 (warning) |
| WildReceipt forgery (found clean, lost after 2× JPEG) | 1.000 / 0.70 (warning < 0.3 MP) | 0.001 / 0.00 | 0.000 / 0.00 |
| WildReceipt forgery (missed) | 0.002 / 0.00 | 0.002 / 0.00 | 0.002 / 0.00 |
| WildReceipt authentic | 0.000 | 0.001 | 0.000 |

Own upload (a 12 MP CORD scan under another name, so no true mask): score 1.000, 6 s. No errors in the browser console or the server log.

**Demo themes (2026-12-15).** The page styles no longer hard-code colours: two palettes (light / dark) are defined once as CSS variables (`:root` and `.dark`) and as Gradio theme pairs (`*_dark`), and every rule uses `var(--app-*)`. Contrast of text on its background (WCAG ratio), light / dark: verdict "found" 5.5 / 6.5, "not found" 7.0 / 7.5, secondary text 5.9 / 7.0, warning 7.7 / 9.0. Exception: the white label of the "Analyse" button on the accent #D9622B is 3.7:1 in the light theme (5.4:1 in the dark one with #E8743C). Checked in Chrome at 1920×1080 with `?__theme=light` and `?__theme=dark`, all four examples in each: same scores as above, no console errors; the whole page down to the examples ends at 990 px. Screenshots `results/final/demo_light_*.png`, `demo_dark_*.png` replace the earlier `demo_0*.png` of the first redesign (still in git history).
