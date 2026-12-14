"""Gradio demo: ensemble of SegFormer-B2 (model A) and SegFormer-B2 + aug (model B).

Upload a document image -> verdict card, before/after slider with the heatmap, close-up of the most
confident region, binary mask. Optionally the image is re-compressed with JPEG 0-3 times before inference
(messenger-style re-sharing), and the re-compressed image is what is shown and analysed.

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

import cv2
import gradio as gr
import matplotlib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import jpeg, read_mask, read_rgb  # noqa: E402
from eval import load_model, pixel_f1_iou, predict_map  # noqa: E402
from model import image_score  # noqa: E402

THR = 0.5          # verdict and mask threshold
HEAT_MIN = 0.1     # heatmap pixels below this stay unpainted
ALPHA = 0.55
MIN_MP = 0.3       # below this the model is unreliable (small WildReceipt photos)
MIN_QUALITY = 80   # JPEG quality below this: unreliable
DISPLAY_SIDE = 1000  # small images are enlarged to about this size for display
CKPTS = {"A": "segformer_b2.pt", "B": "segformer_b2_aug.pt"}
NAMES = {"A": "SegFormer-B2", "B": "SegFormer-B2 + aug"}

# Ensemble, test_v2 clean, threshold 0.5, from results/ensemble_b2_b2aug_test_v2_jpeg0_per_image.csv
# (613 forged + 613 verified authentic; see results.md 2026-12-14)
FNR_ALL, FNR_WR, FPR_ALL = 0.188, 0.258, 0.052

# colours drawn into the output images (pixels, not page styles): boxes and the true field
COL = {"accent": "#D9622B", "gt": (46, 204, 64)}
EXAMPLES_DIR = ROOT / "demo" / "examples"
# file -> caption; the true mask is <stem>_mask.png next to it
EXAMPLES = {
    "cord_forged_v2_000000142.png": "CORD — подделка (находится)",
    "wildreceipt_forged_median_v2_000000365.png": "WildReceipt — подделка (найдена чисто, теряется после 2× JPEG)",
    "wildreceipt_forged_worst_v2_000000404.png": "WildReceipt — подделка (модель пропускает)",
    "wildreceipt_authentic_v2_000000365.png": "WildReceipt — подлинник",
}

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


def true_mask(path: str, shape) -> np.ndarray | None:
    """Ground-truth mask if the file is one of the bundled examples (matched by name and size)."""
    name = Path(path).name
    m = EXAMPLES_DIR / (Path(name).stem + "_mask.png")
    if name not in EXAMPLES or not m.exists():
        return None
    gt = read_mask(str(m), shape).astype(bool)
    return gt if gt.shape == tuple(shape[:2]) else None


# ---------------------------------------------------------------- drawing
def _thick(img):
    return max(1, round(max(img.shape[:2]) / 500))


def regions(prob: np.ndarray, min_px: int = 16):
    """Connected regions of prob >= THR: list of (x, y, w, h, max prob), most confident first."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((prob >= THR).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_px:
            out.append((int(x), int(y), int(w), int(h), float(prob[lab == i].max())))
    return sorted(out, key=lambda r: -r[4])


def dashed_contour(img: np.ndarray, mask: np.ndarray, color, t: int, dash: int = 8):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    d = dash * t
    for c in cs:
        pts = c[:, 0]
        for i in range(len(pts) - 1):
            if (i // d) % 2 == 0:
                cv2.line(img, tuple(int(v) for v in pts[i]), tuple(int(v) for v in pts[i + 1]), color, t, cv2.LINE_AA)


def heatmap(img: np.ndarray, prob: np.ndarray, regs, gt=None) -> np.ndarray:
    """inferno heatmap (prob >= HEAT_MIN), boxes with score around regions >= THR, dashed true field."""
    colors = (matplotlib.colormaps["inferno"](prob)[..., :3] * 255).astype(np.float32)
    out = img.astype(np.float32)
    hot = prob >= HEAT_MIN
    out[hot] = (1 - ALPHA) * out[hot] + ALPHA * colors[hot]
    out = out.round().astype(np.uint8)
    t = _thick(img)
    accent = tuple(int(COL["accent"][i:i + 2], 16) for i in (1, 3, 5))
    if gt is not None and gt.any():
        dashed_contour(out, gt, COL["gt"], t + 1)
    fs = 0.45 * t
    for x, y, w, h, p in regs:
        cv2.rectangle(out, (x - 2 * t, y - 2 * t), (x + w + 2 * t, y + h + 2 * t), accent, t + 1)
        label = f"{p:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        ty = y - 3 * t if y - 3 * t - th > 0 else y + h + 3 * t + th
        cv2.rectangle(out, (x - 2 * t, ty - th - 2 * t), (x - 2 * t + tw + 4 * t, ty + 2 * t), accent, -1)
        cv2.putText(out, label, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t, cv2.LINE_AA)
    return out


def close_up(img: np.ndarray, reg, zoom: int = 3, max_side: int = 1400) -> np.ndarray:
    """The most confident region with some context, enlarged x3 (less if it would be huge)."""
    x, y, w, h, _ = reg
    pad = max(16, int(0.3 * max(w, h)))
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    crop = img[y0:y1, x0:x1].copy()
    z = max(1, min(zoom, max_side // max(crop.shape[:2])))
    crop = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    accent = tuple(int(COL["accent"][i:i + 2], 16) for i in (1, 3, 5))
    cv2.rectangle(crop, ((x - x0) * z, (y - y0) * z), ((x - x0 + w) * z, (y - y0 + h) * z), accent, 2)
    return crop


# ---------------------------------------------------------------- pipeline
def run(path: str, n_jpeg: int = 0, quality: int = 85):
    """Full pipeline for one file: read -> optional JPEG chain -> ensemble -> outputs."""
    if path is None:
        raise gr.Error("Загрузите изображение.")
    img = recompress(read_rgb(path), n_jpeg, quality)
    t = time.perf_counter()
    prob, scores = analyse(img)
    if _device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t
    gt = true_mask(path, img.shape)
    regs = regions(prob)
    # display only: small images are enlarged (nearest, integer factor) so boxes and labels stay readable
    k = max(1, DISPLAY_SIDE // max(img.shape[:2]))
    big = lambda a: np.repeat(np.repeat(a, k, 0), k, 1) if k > 1 else a  # noqa: E731
    shown = big(img)
    regs_big = [(x * k, y * k, w * k, h * k, p) for x, y, w, h, p in regs]
    vis = heatmap(shown, big(prob), regs_big, big(gt) if gt is not None else None)
    return {"img": img, "prob": prob, "scores": scores, "seconds": seconds, "gt": gt, "regions": regs,
            "shown": shown, "vis": vis, "mask": ((prob >= THR) * 255).astype(np.uint8)}


def warnings_for(img, n_jpeg, quality):
    why = []
    mp = img.shape[0] * img.shape[1] / 1e6
    if mp < MIN_MP:
        why.append(f"маленькое изображение ({mp:.2f} Мп < {MIN_MP} Мп)")
    if int(n_jpeg) > 0 and int(quality) < MIN_QUALITY:
        why.append(f"пересжатие JPEG с качеством {int(quality)} < {MIN_QUALITY}")
    return why


def verdict_html(s, why, iou=None) -> str:
    found = s["ensemble"] >= THR
    kind = "found" if found else "notfound"
    title = "Найдены следы подделки" if found else "Следов подделки не найдено"
    pos = min(max(s["ensemble"], 0), 1) * 100
    warn = (f'<div class="warn">⚠ Зона, где модель ненадёжна: {"; ".join(why)}</div>' if why else "")
    iou_txt = f' · IoU с настоящим полем: <b>{iou:.2f}</b>' if iou is not None else ""
    return f"""
<div class="verdict {kind}">
  <div class="v-title">{title}</div>
  <div class="v-sub">Это не доказательство подлинности.</div>
  <div class="bar"><div class="fill" style="width:{pos:.1f}%"></div><div class="thr" title="порог 0.5"></div></div>
  <div class="bar-legend"><span>0</span><span>порог 0.5</span><span>1</span></div>
  <div class="v-scores">score ансамбля <b>{s['ensemble']:.3f}</b> · A ({NAMES['A']}) {s['A']:.3f} · B ({NAMES['B']}) {s['B']:.3f}{iou_txt}</div>
  <div class="v-rates">На тесте v2 при этом пороге пропускается {FNR_ALL:.0%} подделок (WildReceipt — {FNR_WR:.0%}),
    ложных срабатываний {FPR_ALL:.0%}.</div>
  {warn}
</div>"""


def ui_predict(path, n_jpeg, quality):
    n_jpeg = int(n_jpeg)
    r = run(path, n_jpeg, quality)
    img, s = r["img"], r["scores"]
    iou = None
    if r["gt"] is not None and r["gt"].any():
        iou = pixel_f1_iou(r["prob"] >= THR, r["gt"])[1]
    html = verdict_html(s, warnings_for(img, n_jpeg, quality), iou)
    crop = close_up(img, r["regions"][0]) if r["regions"] else None
    crop_md = "" if crop is not None else "Подозрительных областей нет."
    jpeg_txt = "без пересжатия" if n_jpeg == 0 else f"{n_jpeg}× JPEG, качество {int(quality)}"
    details = (f"Вход: {img.shape[1]}×{img.shape[0]} px ({img.shape[0] * img.shape[1] / 1e6:.2f} Мп), {jpeg_txt}. "
               f"Областей ≥ 0.5: {len(r['regions'])}, площадь маски {(r['mask'] > 0).mean() * 100:.2f}%. "
               f"Инференс: {r['seconds']:.2f} с на {_device}.")
    return (html, gr.update(value=(r["shown"], r["vis"]), visible=True), gr.update(visible=False),
            gr.update(value=crop, visible=crop is not None), gr.update(value=crop_md, visible=crop is None),
            r["mask"], details)


# ---------------------------------------------------------------- UI
def pick_example(evt: gr.SelectData):
    """Gallery click -> the example file goes to the input (its name lets run() find the true mask)."""
    return str(EXAMPLES_DIR / list(EXAMPLES)[evt.index])


# Two palettes, one set of rules: colours are defined only as variables (light in :root, dark in .dark,
# which Gradio puts on <body>); the rules below use var(--...) exclusively.
PALETTE = {
    "light": {"bg": "#F7F5F0", "card": "#FFFFFF", "border": "#E6E1D6", "img": "#EFEBE3", "text": "#14213D",
              "text2": "#5B6478", "accent": "#D9622B", "found": "#B4461A", "notfound": "#4A5A75",
              "bar": "#E6E1D6", "badge-bg": "#E8EEF7", "badge-text": "#1F5A99", "badge-acc-bg": "#FBE9E0",
              "badge-acc-text": "#A63F14", "warn-bg": "#FFF4C2", "warn-text": "#5E4A00", "warn-border": "#E9CB5A",
              "gt": "#1E9E35"},
    "dark": {"bg": "#12161F", "card": "#1B2130", "border": "#2A3142", "img": "#222938", "text": "#E8EAF0",
             "text2": "#A3ABBD", "accent": "#E8743C", "found": "#F08A55", "notfound": "#9FB2D1",
             "bar": "#2A3142", "badge-bg": "#22314A", "badge-text": "#9CC2F0", "badge-acc-bg": "#3A2418",
             "badge-acc-text": "#F2A27A", "warn-bg": "#3A3112", "warn-text": "#F2D57E", "warn-border": "#6E5B1E",
             "gt": "#3DDC5A"},
}
HEAT_GRADIENT = "#000004, #781C6D, #ED6925, #FCFFA4"  # inferno: the same colours in both themes


def _vars(p):
    return " ".join(f"--app-{k}: {v};" for k, v in p.items()) + f" --app-heat: linear-gradient(90deg, {HEAT_GRADIENT});"


CSS = f"""
:root {{ {_vars(PALETTE['light'])} }}
.dark {{ {_vars(PALETTE['dark'])} }}
.gradio-container {{ background: var(--app-bg) !important; max-width: 1840px !important; color: var(--app-text); }}
h1, h2, h3, .v-title, .card-title {{ font-family: 'Space Grotesk', 'Inter', sans-serif !important; }}
.card {{ background: var(--app-card) !important; border: 1px solid var(--app-border) !important;
         border-radius: 12px !important; padding: 12px !important; gap: 8px !important; }}
.card .block, .card .form {{ margin: 0 !important; }}
.card-title {{ font-size: 17px; font-weight: 700; color: var(--app-text); background: none; padding: 0; margin: 0; }}
.header h1 {{ margin: 0 0 2px 0; font-size: 26px; color: var(--app-text); }}
.header p {{ margin: 0 0 8px 0; color: var(--app-text2); }}
.badge {{ display: inline-block; padding: 3px 10px; margin-right: 6px; border-radius: 999px; font-size: 13px;
          font-weight: 600; background: var(--app-badge-bg); color: var(--app-badge-text); }}
.badge.acc {{ background: var(--app-badge-acc-bg); color: var(--app-badge-acc-text); }}
.verdict {{ background: var(--app-card); border: 1px solid var(--app-border); border-left-width: 6px;
            border-radius: 12px; padding: 12px 16px; color: var(--app-text); }}
.verdict.found {{ border-left-color: var(--app-found); }}
.verdict.notfound {{ border-left-color: var(--app-notfound); }}
.verdict.found .v-title {{ color: var(--app-found); }}
.verdict.notfound .v-title {{ color: var(--app-notfound); }}
.verdict.found .fill {{ background: var(--app-found); }}
.verdict.notfound .fill {{ background: var(--app-notfound); }}
.v-title {{ font-size: 26px; font-weight: 700; line-height: 1.15; }}
.v-sub {{ font-size: 12px; color: var(--app-text2); margin-bottom: 8px; }}
.bar {{ position: relative; height: 12px; background: var(--app-bar); border-radius: 6px; overflow: hidden; }}
.bar .fill {{ height: 100%; border-radius: 6px; }}
.bar .thr {{ position: absolute; left: 50%; top: 0; width: 2px; height: 12px; background: var(--app-text); }}
.bar-legend {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--app-text2); margin-top: 2px; }}
.v-scores {{ font-size: 13px; color: var(--app-text); margin-top: 4px; }}
.v-rates {{ font-size: 12px; color: var(--app-text2); margin-top: 4px; }}
.warn {{ margin-top: 8px; padding: 6px 10px; border-radius: 8px; font-size: 13px;
         background: var(--app-warn-bg); color: var(--app-warn-text); border: 1px solid var(--app-warn-border); }}
.placeholder {{ height: 560px; display: flex; align-items: center; justify-content: center; text-align: center;
                background: var(--app-img); border: 1px dashed var(--app-border); border-radius: 12px;
                color: var(--app-text2); font-size: 17px; }}
.imgbox, .imgbox .image-container, .imgbox .image-frame, .imgbox button {{ background: var(--app-img) !important; }}
/* segmented 0/1/2/3 switch: no radio circles */
.seg .wrap {{ display: flex !important; gap: 0 !important; border: 1px solid var(--app-border); border-radius: 10px;
              overflow: hidden; }}
.seg label {{ flex: 1; justify-content: center; margin: 0 !important; border-radius: 0 !important; border: none !important;
              box-shadow: none !important; background: var(--app-img) !important; color: var(--app-text) !important; }}
.seg label + label {{ border-left: 1px solid var(--app-border) !important; }}
.seg label.selected {{ background: var(--app-accent) !important; color: var(--app-card) !important; font-weight: 700; }}
.seg input[type=radio] {{ display: none !important; }}
/* example gallery: caption under the picture, all four visible */
.examples .grid-wrap, .examples .grid-container {{ height: auto !important; min-height: 0 !important;
    max-height: none !important; overflow: visible !important; }}
.examples .grid-container {{ grid-auto-rows: min-content !important; }}
.imgbox img {{ background: transparent !important; }}
.examples .thumbnail-item {{ display: flex !important; flex-direction: column !important; aspect-ratio: auto !important;
                             height: auto !important; background: var(--app-img) !important; border-radius: 10px !important; }}
.examples .thumbnail-item img {{ height: 78px !important; width: 100% !important; object-fit: cover; }}
.examples .caption-label {{ position: static !important; transform: none !important; white-space: normal !important;
                            max-width: none !important; width: 100%; font-size: 11.5px !important; line-height: 1.25;
                            padding: 4px 6px !important; background: transparent !important; color: var(--app-text) !important;
                            border: none !important; text-align: left; overflow: visible !important; }}
.accordion-card {{ background: var(--app-card) !important; border: 1px solid var(--app-border) !important;
                   border-radius: 12px !important; }}
.legend {{ font-size: 12px; color: var(--app-text2); }}
.legend .sw {{ display: inline-block; width: 26px; height: 0; vertical-align: middle; margin: 0 4px 0 10px; }}
.legend .sw.heat {{ height: 10px; width: 60px; background: var(--app-heat); border-radius: 2px; border: 1px solid var(--app-border); }}
.legend .sw.box {{ border-top: 3px solid var(--app-accent); }}
.legend .sw.gt {{ border-top: 3px dashed var(--app-gt); }}
"""

LEGEND = (f'<div class="legend">Перетащите ползунок: исходник ↔ тепловая карта. '
          f'<span class="sw heat"></span>вероятность подделки {HEAT_MIN}–1'
          f'<span class="sw box"></span>область ≥ 0.5 и её score'
          f'<span class="sw gt"></span>настоящее поле (только для примеров)</div>')

LIMITS = """
- **Фото чеков + незнакомый генератор.** На маленьких фото чеков (WildReceipt) подделки GPT-Image-2 пропускаются
  заметно чаще: 26% против 0% на сканах CORD (test_v2, без пересжатия).
- **Поля ниже 15 px.** Чем меньше поле и изображение, тем слабее след: на WildReceipt IoU 0.16 для полей < 15 px против 0.92 для ≥ 45 px.
- **JPEG с качеством < 80.** После пересжатия, как в мессенджерах, след генератора стирается: после 2× JPEG
  пропускается 67% подделок test_v2. Модель B обучена на пересжатиях, но и она теряет мелкие поля.
- Score — это не вероятность подделки документа, а уверенность модели; порог 0.5 выбран заранее, не подобран на тесте.
"""


def theme():
    L, D = PALETTE["light"], PALETTE["dark"]
    pair = lambda name, key: {name: L[key], f"{name}_dark": D[key]}  # noqa: E731
    kw = {}
    for name, key in [("body_background_fill", "bg"), ("body_text_color", "text"), ("body_text_color_subdued", "text2"),
                      ("background_fill_primary", "card"), ("background_fill_secondary", "img"),
                      ("block_background_fill", "card"), ("block_border_color", "border"), ("border_color_primary", "border"),
                      ("block_label_background_fill", "card"), ("block_label_text_color", "text2"),
                      ("block_title_text_color", "text"), ("block_info_text_color", "text2"),
                      ("input_background_fill", "img"), ("input_border_color", "border"),
                      ("button_primary_background_fill", "accent"), ("button_primary_background_fill_hover", "found"),
                      ("button_primary_text_color", "card"), ("slider_color", "accent"),
                      ("checkbox_label_background_fill", "img"), ("checkbox_label_background_fill_selected", "accent"),
                      ("checkbox_label_text_color", "text"), ("checkbox_label_text_color_selected", "card"),
                      ("button_secondary_background_fill", "img"), ("button_secondary_text_color", "text"),
                      ("panel_background_fill", "card"), ("panel_border_color", "border")]:
        kw.update(pair(name, key))
    accent = L["accent"]
    return gr.themes.Base(
        primary_hue=gr.themes.Color(*([accent] * 11)),
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    ).set(block_radius="12px", block_border_width="1px", block_shadow="none", **kw)


def build_ui():
    with gr.Blocks(title="Детектор ИИ-подделок в документах") as demo:
        gr.HTML('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&display=swap">'
                '<div class="header"><h1>Детектор ИИ-подделок в документах</h1>'
                '<p>Находит поля чеков и форм (суммы, даты, номера), перерисованные диффузионной моделью, и показывает, где они.</p>'
                '<span class="badge">Обучение: Gemini + Ideogram (v1)</span>'
                '<span class="badge acc">Тест: GPT-Image-2 (не видел при обучении)</span>'
                '<span class="badge">Порог 0.5</span></div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=340):
                with gr.Column(elem_classes="card"):
                    gr.HTML('<div class="card-title">Вход</div>')
                    # filepath + image_mode=None: gradio passes the uploaded file as is (no re-encoding)
                    inp = gr.Image(type="filepath", image_mode=None, label="Изображение документа", sources=["upload"],
                                   height=150, elem_classes="imgbox")
                    n_jpeg = gr.Radio([0, 1, 2, 3], value=0, label="Пересжатий JPEG (как в мессенджере)",
                                      elem_classes="seg")
                    quality = gr.Slider(60, 95, value=85, step=1, label="Качество JPEG", interactive=False)
                    btn = gr.Button("Анализировать", variant="primary")
                with gr.Column(elem_classes="card"):
                    gr.HTML('<div class="card-title">Примеры из test_v2</div>')
                    gallery = gr.Gallery([(str(EXAMPLES_DIR / f), c) for f, c in EXAMPLES.items()], show_label=False,
                                         columns=2, height="auto", object_fit="cover", allow_preview=False,
                                         elem_classes="examples", container=False)
            with gr.Column(scale=3):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, min_width=420):
                        verdict = gr.HTML('<div class="verdict"><div class="v-sub">Загрузите изображение или выберите пример '
                                          'и нажмите «Анализировать».</div></div>')
                        placeholder = gr.HTML('<div class="placeholder">Выберите пример или загрузите изображение</div>')
                        slider = gr.ImageSlider(label="До / после", format="png", height=560, type="numpy",
                                                show_label=False, slider_position=50, visible=False, elem_classes="imgbox")
                        gr.HTML(LEGEND)
                    with gr.Column(scale=1, min_width=300):
                        with gr.Column(elem_classes="card"):
                            gr.HTML('<div class="card-title">Крупный план</div>')
                            crop = gr.Image(show_label=False, format="png", height=260, visible=False, elem_classes="imgbox")
                            crop_md = gr.Markdown("Самая уверенная найденная область, увеличение ×3.")
                        with gr.Accordion("Подробнее", open=False, elem_classes="accordion-card"):
                            mask = gr.Image(label="Маска (порог 0.5)", format="png", image_mode="L", height=220,
                                            elem_classes="imgbox")
                            details = gr.Markdown()
                        with gr.Accordion("Ограничения", open=False, elem_classes="accordion-card"):
                            gr.Markdown(LIMITS)
        n_jpeg.change(lambda n: gr.update(interactive=int(n) > 0), n_jpeg, quality)
        gallery.select(pick_example, None, inp)
        btn.click(ui_predict, [inp, n_jpeg, quality], [verdict, slider, placeholder, crop, crop_md, mask, details])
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
    build_ui().launch(server_port=args.port, share=args.share, theme=theme(), css=CSS)


if __name__ == "__main__":
    main()
