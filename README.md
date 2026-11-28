# AI document forgery detection

Detect and localize document fields (amounts, dates, numbers) that were re-drawn by diffusion models in photos, scans and screenshots of receipts and forms.

**Research question:** can a localization detector trained on one set of generators generalize to an unseen one (GPT-Image-2), stay robust to messenger-style recompression, and beat TruFor?

## Data

| Dataset | Role | Generators |
|---|---|---|
| [AIForge-Doc v1](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1) | train + "seen generator" test | Gemini 2.5 Flash Image, Ideogram v2 Edit |
| [AIForge-Doc v2](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2) | main "unseen generator" test | GPT-Image-2 |

Masks: 0 = authentic, 255 = forged. Source documents come from CORD, SROIE, WildReceipt and XFUND; train/test splits are made by source document ID to avoid leakage.

## Approach

- RGB branch: SegFormer-B2 (`nvidia/mit-b2`), fine-tuned.
- Noise branch: 30 fixed SRM filters + small CNN, fused with RGB features at 4 levels.
- Lightweight SegFormer-style decoder → pixel mask; image score = mean of top-k mask pixels.
- Training on 512×512 patches at native resolution; sliding-window inference.
- Loss: BCE + soft Dice. Augmentations: 1–3 JPEG passes (q 60–95), down/upscale, blur.

Metrics: image-level AUC-ROC and AP, pixel-level F1 and IoU, plus a degradation curve over 0–3 JPEG recompressions.

## Setup

```bash
pip install -r requirements.txt
```

Both datasets are gated: request access on their HF pages, create a read token at https://huggingface.co/settings/tokens, then:

```bash
export HF_TOKEN=hf_...            # PowerShell: $env:HF_TOKEN = "hf_..."
python src/download.py            # both versions -> data/raw/aiforge_v1, data/raw/aiforge_v2
python src/download.py --only v1  # a single version
```

The download is resumable — just re-run the command if it is interrupted.

v2 authentic images and `source_mapping.csv` are not on the HF hub. Download the full package [AIForge-Doc-v2.0.zip](https://drive.google.com/file/d/14rUt2SIOHSSEW_gYeywIaXtRTaYcwr4T/view) and unzip it into `data/`, so that the result is `data/AIForge-Doc-v2.0/`.

Then build the index and document-grouped splits, and run the checks:

```bash
python src/build_splits.py     # data/index.csv, splits.json, pairs.csv, doc_links.csv
python src/verify_v2_full.py   # cross-check vs source_mapping.csv, results/v2_full_check.json
python src/shortcut_check.py   # metadata-only classifier, results/shortcut_check.json
python src/smoke_test.py       # CPU wiring test on 3 images
```

Notes:
- The official splits leak documents between v1 train and v2 test, so `data/splits.json` regroups by document (recovered from pixels and checked against `source_mapping.csv`).
- Negatives are verified pairs: an authentic image that equals its forgery outside the mask. This matters because v1 authentic files of WildReceipt/SROIE are a different JPEG decode than the one the forgeries were made from.

Details are in [results/results.md](results/results.md).

## Repository layout

```
├── configs/            # yaml experiment configs
├── data/               # datasets (not in git)
├── notebooks/          # visualization, error analysis
├── src/
│   ├── download.py     # fetch AIForge-Doc v1/v2
│   ├── build_splits.py # image index, document IDs from pixels, verified pairs, splits.json
│   ├── verify_v2_full.py # cross-check against the v2 source mapping
│   ├── dataset.py      # patches, augmentations, split loading
│   ├── model.py        # SegFormer + SRM branch
│   ├── losses.py
│   ├── train.py
│   ├── eval.py         # AUC, AP, F1, IoU, compression degradation
│   ├── eval_trufor.py
│   ├── shortcut_check.py
│   └── smoke_test.py   # CPU end-to-end wiring test
├── app/app.py          # Gradio demo
└── results/results.md  # all results, including negative ones
```

## Baselines (from the AIForge-Doc paper, arXiv 2602.20569)

| Method | v1 AUC | v1 pixel IoU | v2 AUC |
|---|---|---|---|
| TruFor zero-shot | 0.751 | 0.358 | 0.599 |
| DocTamper zero-shot | 0.563 | 0.020 | 0.585 |
| Humans | — | — | 0.501 |

Results of this project: [results/results.md](results/results.md).
