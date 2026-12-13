"""Gradio demo: ensemble of SegFormer-B2 (model A) and SegFormer-B2 + aug (model B).

Upload a document image -> heatmap of forged regions, binary mask and image-level verdict.
Optionally the image is re-compressed with JPEG 0-3 times before inference (messenger-style
re-sharing), and the re-compressed image is what is shown and analysed.

Inference is exactly the one of src/eval.py: sliding window 512 / stride 384 at native resolution,
ensemble map = pixel-wise max of the two probability maps, image score = mean of the top 0.1%
of the ensemble map (model.image_score), threshold 0.5 for both the verdict and the mask.

    python app/app.py                      # http://127.0.0.1:7860, cuda if available
    python app/app.py --device cpu --models-dir models
"""

import argparse
import sys
import time
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import jpeg, read_rgb  # noqa: E402
from eval import load_model, predict_map  # noqa: E402
from model import image_score  # noqa: E402

THR = 0.5
ALPHA = 0.5
CKPTS = {"A": "segformer_b2.pt", "B": "segformer_b2_aug.pt"}
NAMES = {"A": "SegFormer-B2", "B": "SegFormer-B2 + aug"}
EXAMPLES_DIR = ROOT / "demo" / "examples"
EXAMPLES = ["cord_forged_v2_000000142.png", "wildreceipt_forged_median_v2_000000365.png",
            "wildreceipt_forged_worst_v2_000000404.png", "wildreceipt_authentic_v2_000000365.png"]

_models: dict = {}
_device = "cuda" if torch.cuda.is_available() else "cpu"


def get_models(models_dir: Path = ROOT / "models"):
    """Load both checkpoints once (RGB-only SegFormer-B2, no noise branch)."""
    if not _models:
        for k, f in CKPTS.items():
            path = models_dir / f
            if not path.exists():
                raise FileNotFoundError(f"{path} not found: put the checkpoints into {models_dir} (see README, Demo)")
            _models[k] = load_model(str(path), _device, use_noise=False)
    return _models


def recompress(img: np.ndarray, n_jpeg: int, quality: int) -> np.ndarray:
    """n successive JPEG passes at a fixed quality (the same cv2 encoder as in training/eval)."""
    for _ in range(int(n_jpeg)):
        img = jpeg(img, int(quality))
    return img


@torch.no_grad()
def analyse(img: np.ndarray, batch: int = 4):
    """Return (ensemble map as numpy, {"A": score, "B": score, "ensemble": score})."""
    models = get_models()
    with torch.autocast("cuda", dtype=torch.float16, enabled=_device == "cuda"):
        maps = {k: predict_map(m, img, patch=512, stride=384, batch=batch, device=_device) for k, m in models.items()}
    ens = torch.maximum(maps["A"], maps["B"]).float()
    scores = {k: float(image_score(p.float()[None])) for k, p in maps.items()}
    scores["ensemble"] = float(image_score(ens[None]))
    return ens.cpu().numpy(), scores


def overlay(img: np.ndarray, prob: np.ndarray, cmap="jet") -> np.ndarray:
    """Semi-transparent heatmap over the image; pixels below THR are left untouched."""
    colors = (matplotlib.colormaps[cmap](prob)[..., :3] * 255).astype(np.float32)
    out = img.astype(np.float32)
    hot = prob >= THR
    out[hot] = (1 - ALPHA) * out[hot] + ALPHA * colors[hot]
    return out.round().astype(np.uint8)


def run(path: str, n_jpeg: int = 0, quality: int = 75):
    """Full pipeline for one file: read -> optional JPEG chain -> ensemble -> outputs."""
    if path is None:
        raise gr.Error("Upload an image first.")
    img = recompress(read_rgb(path), n_jpeg, quality)
    t = time.perf_counter()
    prob, scores = analyse(img)
    if _device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t
    mask = ((prob >= THR) * 255).astype(np.uint8)
    return overlay(img, prob), mask, scores, seconds, img


def ui_predict(path, n_jpeg, quality):
    vis, mask, s, seconds, img = run(path, n_jpeg, quality)
    forged = s["ensemble"] >= THR
    verdict = "🔴 **ПОДДЕЛКА**" if forged else "🟢 **ПОДЛИННИК**"
    jpeg_txt = "без пересжатия" if int(n_jpeg) == 0 else f"{int(n_jpeg)}× JPEG, качество {int(quality)}"
    text = (f"### {verdict}\n\n"
            f"| | score |\n|---|---|\n"
            f"| **ансамбль (max карт)** | **{s['ensemble']:.3f}** |\n"
            f"| модель A ({NAMES['A']}) | {s['A']:.3f} |\n"
            f"| модель B ({NAMES['B']}) | {s['B']:.3f} |\n\n"
            f"Порог 0.5. Вход: {img.shape[1]}×{img.shape[0]} px, {jpeg_txt}. "
            f"Площадь маски: {(mask > 0).mean() * 100:.2f}% изображения. "
            f"Инференс: {seconds:.1f} с на {_device}.")
    return vis, mask, text


def build_ui():
    with gr.Blocks(title="AI document forgery detector") as demo:
        gr.Markdown("# Детектор ИИ-подделок в документах\n"
                    "Ансамбль SegFormer-B2 и SegFormer-B2 + aug (попиксельный max карт), обучение на AIForge-Doc v1. "
                    "Цветом показаны области с вероятностью подделки ≥ 0.5. "
                    "Слайдеры JPEG пересжимают изображение перед анализом, как при пересылке в мессенджере.")
        with gr.Row():
            with gr.Column(scale=1):
                # filepath + image_mode=None: gradio passes the uploaded file as is (no re-encoding)
                inp = gr.Image(type="filepath", image_mode=None, label="Изображение документа", sources=["upload"])
                n_jpeg = gr.Slider(0, 3, value=0, step=1, label="Число пересжатий JPEG")
                quality = gr.Slider(60, 95, value=75, step=1, label="Качество JPEG")
                btn = gr.Button("Анализировать", variant="primary")
                gr.Examples([[str(EXAMPLES_DIR / f), 0, 75] for f in EXAMPLES], inputs=[inp, n_jpeg, quality],
                            label="Примеры из test_v2 (GPT-Image-2, не виден при обучении)")
            with gr.Column(scale=2):
                txt = gr.Markdown()
                with gr.Row():
                    # png: the default webp output is lossy and would hide JPEG artefacts
                    vis = gr.Image(label="Тепловая карта (на анализируемом изображении)", format="png")
                    mask = gr.Image(label="Маска (порог 0.5)", format="png", image_mode="L")
        btn.click(ui_predict, [inp, n_jpeg, quality], [vis, mask, txt])
    return demo


def main():
    global _device
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--device", choices=["cuda", "cpu"], default=_device)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    args = ap.parse_args()
    _device = args.device
    get_models(Path(args.models_dir))  # fail early if the weights are missing
    print(f"models loaded on {_device}", flush=True)
    build_ui().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
