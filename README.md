# AI document forgery detection

Detect and localize document fields (amounts, dates, numbers) that were re-drawn by diffusion models in photos, scans and screenshots of receipts and forms.

**Research question:** can a localization detector trained on one set of generators generalize to an unseen one (GPT-Image-2), stay robust to messenger-style recompression, and beat TruFor?

## Datasets

| Dataset | Role | Generators |
|---|---|---|
| [AIForge-Doc v1](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1) | train + "seen generator" test | Gemini 2.5 Flash Image, Ideogram v2 Edit |
| [AIForge-Doc v2](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2) | main "unseen generator" test | GPT-Image-2 |

Masks: 0 = authentic, 255 = forged. Source documents come from CORD, SROIE, WildReceipt and XFUND; train/test splits are made by source document ID to avoid leakage.

Licence: AIForge-Doc v1 and v2 are released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, attribution, share-alike); the source corpora keep their own licences. The four demo images in `demo/examples/` are AIForge-Doc v2 test images under the same licence.

## Approach

- RGB branch: SegFormer-B2 (`nvidia/mit-b2`), fine-tuned.
- Noise branch: 30 fixed SRM filters + small CNN, fused with RGB features at 4 levels.
- Lightweight SegFormer-style decoder → pixel mask; image score = mean of top-k mask pixels.
- Training on 512×512 patches at native resolution; sliding-window inference.
- Loss: BCE + soft Dice. Augmentations: 1–3 JPEG passes (q 60–95), down/upscale, blur.

Metrics: image-level AUC-ROC and AP, pixel-level F1 and IoU, plus a degradation curve over 0–3 JPEG recompressions.

## Quick start (setup from a clean clone)

**The demo and its examples work without downloading any data: only the two model weights from the release are
needed** (steps 1–2, then [Demo](#demo)). The full datasets (~20 GB, Hugging Face token required) are needed only to
reproduce the evaluation ([Data download](#data-download), [Evaluation](#evaluation)).

Models, as in [results/results.md](results/results.md): **A = SegFormer-B2** (`models/segformer_b2.pt`),
**B = B2 + aug**, i.e. SegFormer-B2 trained with degradation augmentations (`models/segformer_b2_aug.pt`).
The demo uses their ensemble (pixel-wise max of the two maps).

Tested on Windows 11 (RTX 4050 laptop and CPU only) with Python 3.12; the same commands work on Linux with the
paths in the comments.

### 1. Python environment

```bash
git clone https://github.com/haykarapetyan/ai-doc-forgery-detection.git
cd ai-doc-forgery-detection
py -3.12 -m venv .venv                 # Linux/macOS: python3.12 -m venv .venv
.venv\Scripts\activate                 # cmd. PowerShell: .venv\Scripts\Activate.ps1 ; Git Bash: source .venv/Scripts/activate
                                       # Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
# PyTorch first, with the wheel that matches your machine:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134   # NVIDIA GPU (cu124 for older drivers)
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU only
pip install -r requirements.txt
```

All commands below are run from the repository root with the venv active. If PowerShell refuses to run
`Activate.ps1` ("running scripts is disabled"), allow it for the current window only:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

### 2. Model weights

The two checkpoints (~100 MB each) are not in git; they are assets of the GitHub release
[v1.0](https://github.com/haykarapetyan/ai-doc-forgery-detection/releases/tag/v1.0):

```bash
python scripts/download_weights.py     # -> models/segformer_b2.pt, models/segformer_b2_aug.pt (sha256 checked)
```

While the repository is private, the script needs read access: it uses `GITHUB_TOKEN` / `GH_TOKEN` or a logged-in
GitHub CLI (`gh auth login`). Alternatively download both files from the release page by hand into `models/`.

| file | model | training config |
|---|---|---|
| `models/segformer_b2.pt` | A = SegFormer-B2 | `configs/segformer_b2.yaml` |
| `models/segformer_b2_aug.pt` | B = B2 + aug (SegFormer-B2 + degradation augmentations) | `configs/segformer_b2_aug.yaml` |

The first model load also fetches the `nvidia/mit-b2` config from the Hugging Face Hub (a few KB, no token needed).
On Windows `huggingface_hub` may warn that symlinks are not supported; the warning is harmless.

## Demo

```bash
python app/app.py                      # http://127.0.0.1:7860 ; cuda if available, else cpu
python app/app.py --device cpu         # force CPU;  --share for a public gradio.live link
```

Only the weights are needed, not the datasets. Upload a receipt or form (PNG/JPEG) or click one of the four
examples, choose the number of JPEG re-compressions (0–3, as when an image is forwarded in a messenger) and the
quality (60–95, default 85), and press *Analyse*. The page shows: a verdict card ("traces of forgery found" /
"not found" at score 0.5, with a reminder that "not found" is not a proof of authenticity, the scores of the
ensemble and of A and B, and the miss / false-alarm rates of the ensemble on test_v2), a yellow warning when the
input is in a zone where the model is unreliable (< 0.3 MP, or JPEG quality < 80), a before/after slider with the
heatmap (inferno, probability ≥ 0.1), boxes with scores around regions ≥ 0.5 and, for the examples, the true forged
field as a green dashed line with its IoU; a ×3 close-up of the most confident region; the binary mask and timing
under "Details"; the known limitations. The analysed (re-compressed) image is the one shown.
Light and dark themes follow the system setting (force one with `?__theme=light` or `?__theme=dark`); screenshots: `results/final/demo_light_*.png`, `demo_dark_*.png`. Works offline (`HF_HUB_OFFLINE=1`) once the `nvidia/mit-b2` config is cached.
Four test_v2 examples are in [`demo/examples/`](demo/examples/README.md).

Inference is the one of `src/eval.py` (sliding window 512 / stride 384 at native resolution, pixel-wise max of the
two maps, image score = mean of the top 0.1% of the map). Time per image, both models: 0.2 s (0.15 MP receipt),
1 s (2 MP), 6 s (12 MP) on an RTX 4050 laptop GPU; 1.3 s, 15 s and 61 s on a Core Ultra 9 185H CPU.

## Data download

Needed for evaluation and training, not for the demo. Both datasets are gated: request access on their HF pages
([v1](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1), [v2](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2),
approved at once), create a read token at https://huggingface.co/settings/tokens, then:

```bash
set HF_TOKEN=hf_...                    # PowerShell: $env:HF_TOKEN = "hf_..."   Linux: export HF_TOKEN=hf_...
python src/download.py --only v1 --revision b8db5654e9be43b0afcc45f8d570daf8bef96d41   # v1.0.0 -> data/raw/aiforge_v1
python src/download.py --only v2 --revision 6c9f740189cb6eeffc23c2f2c6bae164b2008b85   # -> data/raw/aiforge_v2
```

The revisions are pinned on purpose: the hub `main` of v1 now serves v1.0.1, whose file names no longer match
`data/splits.json` (see results.md, 2026-12-03). Downloads are resumable: re-run the command if it is interrupted.

v2 authentic images (the verified negatives of the v2 test) are not on the hub; they are in the full v2 package
on Google Drive (6.7 GB, sha256 `e546e32e309f54c7dfcf3c4c32ca85c141f61311e321fff00a84816e4868e4d0`):

1. Open https://drive.google.com/file/d/14rUt2SIOHSSEW_gYeywIaXtRTaYcwr4T/view and click *Download*, then
   *Download anyway* (Drive cannot virus-scan a file this large). Or from the command line:
   `pip install gdown` and `gdown 14rUt2SIOHSSEW_gYeywIaXtRTaYcwr4T -O data/raw/AIForge-Doc-v2.0.zip`.
2. Unzip into `data/` so that the result is `data/AIForge-Doc-v2.0/TestingSet/authentic/...`:
   `python -m zipfile -e data/raw/AIForge-Doc-v2.0.zip data/`

`data/splits.json` (document-grouped splits) and `data/pairs.csv` (verified pairs) are in git, so nothing has to be
rebuilt. To reproduce them from the raw data (not needed for evaluation; it overwrites both files):

```bash
python src/build_splits.py     # data/index.csv, splits.json, pairs.csv, doc_links.csv
python src/apply_v1_errata.py --removed <path to removed_in_v1.0.1.csv from AIForge-Doc v1.0.1>
python src/verify_v2_full.py   # cross-check vs source_mapping.csv, results/v2_full_check.json
python src/shortcut_check.py   # metadata-only classifier, results/shortcut_check.json
```

Notes:
- The official splits leak documents between v1 train and v2 test, so `data/splits.json` regroups by document (recovered from pixels and checked against `source_mapping.csv`).
- Negatives are verified pairs: an authentic image that equals its forgery outside the mask. This matters because v1 authentic files of WildReceipt/SROIE are a different JPEG decode than the one the forgeries were made from.

## Evaluation

```bash
# one model, quick check on 40 random test_v2 images, clean and after 2 JPEG passes (q 60-95); ~2 min on a laptop GPU:
python src/eval.py --ckpt models/segformer_b2_aug.pt --no-noise --split test_v2 --limit 40 --jpeg 0 2
# the ensemble (A + B), full test_v2, all JPEG levels (~1.5 min per level on a 4090):
python src/eval_ensemble.py --ckpt-a models/segformer_b2.pt --ckpt-b models/segformer_b2_aug.pt \
    --split test_v2 --jpeg 0 1 2 3 --out results/ensemble_b2_b2aug_test_v2
```

The final tables, figures and confidence intervals are computed from the saved per-image CSVs in `results/`
(no inference, no images needed; only `data/pairs.csv` and the two `metadata.jsonl`):

```bash
python src/final_report.py     # results/final: main table, degradation and per-source figures, error analysis
python src/bootstrap.py        # results/final/bootstrap.md: 95% CIs, paired bootstrap over documents
python src/final_examples.py   # results/final/examples: example figures (needs the test images and weights)
```

The markdown and CSV outputs of `final_report.py` and `bootstrap.py` are reproduced byte for byte; the PNG figures
may differ in bytes with another matplotlib version.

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
│   ├── eval_ensemble.py # pixel-wise max of two models
│   ├── eval_trufor.py
│   ├── final_report.py # final tables, figures, error analysis
│   ├── bootstrap.py    # 95% CIs, paired bootstrap over documents
│   ├── shortcut_check.py
│   └── smoke_test.py   # CPU end-to-end wiring test
├── app/app.py          # Gradio demo
├── demo/examples/      # 4 test_v2 images for the demo
├── models/             # checkpoints (not in git, scripts/download_weights.py)
├── scripts/            # weights download, cloud run scripts
└── results/results.md  # all results, including negative ones
```

## Baselines (from the AIForge-Doc paper, arXiv 2602.20569)

| Method | v1 AUC | v1 pixel IoU | v2 AUC |
|---|---|---|---|
| TruFor zero-shot | 0.751 | 0.358 | 0.599 |
| DocTamper zero-shot | 0.563 | 0.020 | 0.585 |
| Humans | — | — | 0.501 |

Results of this project: [results/results.md](results/results.md).
