"""Build an image index, recover source-document IDs by pixel content, and write splits.

Why pixel content: v1 metadata has no source image_id, 12 v1 spec_ids are reused
for different documents, and authentic filenames use mixed schemes (sha1, cord_N,
SROIE ids with "(1)" duplicates). A forgery is identical to its source outside the
tampered bbox, so two images come from the same document if their thumbnails match
once the bboxes are blanked out.

Outputs:
    data/index.csv    one row per image (forged + authentic, v1 + v2) with metadata
    data/splits.json  train / val / test lists, grouped by recovered doc_id

Usage:
    python src/build_splits.py [--root data/raw]

Matching rule (calibrated by eye on borderline pairs, see results/results.md):
    same doc  <=>  aspect ratios within 2%  AND
                   ( coarse RMS < 1   (pixel-identical outside the bboxes)
                     OR coarse RMS < 8 AND fine Pearson corr >= 0.9 )
The fine check catches the same receipt stored at another resolution; the
correlation (not RMS) is used because mostly-white A4 scans (SROIE) give a low
RMS for *any* two receipts, while their correlation stays low.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
THUMB_PAD = 1  # thumbnail cells to blank around each bbox
FINE = 128     # fine thumbnail side for the second-stage check


# ---------------------------------------------------------------- indexing

def blockiness(gray: np.ndarray) -> float:
    """Ratio of horizontal gradient energy on the 8-px grid vs off-grid.

    ~1.0 for images never JPEG-compressed, >1 when 8x8 block edges are visible.
    """
    d = np.abs(np.diff(gray.astype(np.float32), axis=1))
    cols = np.arange(d.shape[1])
    on = d[:, cols % 8 == 7].mean()
    off = d[:, cols % 8 != 7].mean()
    return float(on / (off + 1e-6))


def read_image(job):
    """Load one image (+ mask if forged) and return metadata and a thumbnail."""
    path, mask_path, thumb = job
    out = {"file_size": os.path.getsize(path)}
    with Image.open(path) as im:
        out["mode"] = im.mode
        out["width"], out["height"] = im.size
        out["png_info_keys"] = ",".join(sorted(k for k in im.info if isinstance(k, str)))
        gray = np.asarray(im.convert("L"))
    out["blockiness"] = blockiness(gray)
    small = Image.fromarray(gray).resize((thumb, thumb), Image.BOX)
    out["thumb"] = np.asarray(small, dtype=np.float32)
    out["fine"] = np.asarray(Image.fromarray(gray).resize((FINE, FINE), Image.BOX), dtype=np.uint8)

    if isinstance(mask_path, str):  # NaN for authentic rows
        with Image.open(mask_path) as m:
            mask = np.asarray(m.convert("L"))
        fg = mask > 127
        out["mask_size_match"] = mask.shape == gray.shape
        out["mask_values"] = ",".join(map(str, np.unique(mask)[:6]))
        out["mask_frac"] = float(fg.mean())
        out["mask_px"] = int(fg.sum())
        if fg.any():
            ys, xs = np.nonzero(fg)
            out["mask_bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return out


def collect_rows(root: Path) -> pd.DataFrame:
    """One row per image file, with provenance from metadata.jsonl."""
    rows = []
    for ver in ("v1", "v2"):
        base = root / f"aiforge_{ver}"
        for line in open(base / "metadata.jsonl", encoding="utf8"):
            r = json.loads(line)
            rows.append({
                "version": ver,
                "role": "forged",
                "official_split": "train" if r["split"] == "training" else "test",
                "path": (base / r["image"]).as_posix(),
                "mask_path": (base / r["mask"]).as_posix(),
                "spec_id": r["spec_id"],
                "image_id": r.get("image_id"),
                "source_dataset": r["source_dataset"],
                "doc_type": r["doc_type"],
                "language": r["language"],
                "field_name": r["field_name"],
                "generator": r["assigned_tool"],
                "bbox": r["bbox_xyxy"],
                "orig_len": len(r["original_value"]),
            })
        for sub, split in (("TrainingSet", "train"), ("TestingSet", "test")):
            adir = base / sub / "authentic"
            if not adir.exists():
                continue  # v2 authentics are not on the HF hub
            for p in sorted(adir.glob("*.png")):
                rows.append({
                    "version": ver, "role": "authentic", "official_split": split,
                    "path": p.as_posix(), "mask_path": None, "authentic_name": p.stem,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- doc matching

def thumb_weights(df: pd.DataFrame, thumb: int) -> np.ndarray:
    """Per-image weight map: 0 over the (padded) tampered bbox, 1 elsewhere."""
    w = np.ones((len(df), thumb, thumb), np.float32)
    for i, (bbox, W, H) in enumerate(zip(df["bbox"], df["width"], df["height"])):
        if not isinstance(bbox, list):
            continue
        x1, y1, x2, y2 = bbox
        cx1 = max(int(x1 / W * thumb) - THUMB_PAD, 0)
        cy1 = max(int(y1 / H * thumb) - THUMB_PAD, 0)
        cx2 = min(int(np.ceil((x2 + 1) / W * thumb)) + THUMB_PAD, thumb)
        cy2 = min(int(np.ceil((y2 + 1) / H * thumb)) + THUMB_PAD, thumb)
        w[i, cy1:cy2, cx1:cx2] = 0
    return w.reshape(len(df), -1)


def pairwise_rms(T: np.ndarray, Wt: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Weighted RMS distance between all thumbnails, ignoring both images' bboxes.

    sum w_i w_j (t_i - t_j)^2 expands into three matrix products, so the whole
    N x N matrix is computed with BLAS instead of a Python double loop.
    """
    n = len(T)
    wt, wt2 = Wt * T, Wt * T * T
    D = np.empty((n, n), np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        num = wt2[s:e] @ Wt.T - 2 * wt[s:e] @ wt.T + Wt[s:e] @ wt2.T
        den = Wt[s:e] @ Wt.T
        D[s:e] = np.sqrt(np.maximum(num, 0) / np.maximum(den, 1))
    return D


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def weighted_corr(a, b, w):
    w = w / w.sum()
    a, b = a - (w * a).sum(), b - (w * b).sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum() + 1e-9))


def find_links(df, D, fine, Wf, thr_exact, thr_coarse, min_corr, aspect_tol=0.02):
    """Return a DataFrame of linked pairs (i, j, coarse, corr, rule)."""
    aspect = (df["width"] / df["height"]).to_numpy()
    same_shape = np.abs(aspect[:, None] / aspect[None, :] - 1) < aspect_tol
    cand = np.triu(same_shape & (D < thr_coarse), 1)
    links = []
    for i, j in zip(*np.nonzero(cand)):
        if D[i, j] < thr_exact:
            links.append((i, j, float(D[i, j]), np.nan, "exact"))
            continue
        c = weighted_corr(fine[i], fine[j], Wf[i] * Wf[j])
        if c >= min_corr:
            links.append((i, j, float(D[i, j]), c, "fine"))
    return pd.DataFrame(links, columns=["i", "j", "coarse", "corr", "rule"])


def assign_doc_ids(n, links):
    """Union-find over linked pairs -> one doc_id per connected component."""
    uf = UnionFind(n)
    for i, j in zip(links["i"], links["j"]):
        uf.union(i, j)
    roots = np.array([uf.find(i) for i in range(n)])
    # stable, readable ids: doc_00000 ... ordered by first appearance
    _, first = np.unique(roots, return_index=True)
    order = {r: k for k, r in enumerate(roots[np.sort(first)])}
    return np.array([f"doc_{order[r]:05d}" for r in roots])


# ---------------------------------------------------------------- splits

def make_splits(df: pd.DataFrame, val_frac: float) -> dict:
    """Test forgeries keep official membership; every doc touching a test leaves train.

    535/812 official v1 test authentics are the sources of v1 *train* forgeries.
    Removing all of them from train would cost ~560 training forgeries, so for
    trained models the v1 negatives are "clean": official test authentics whose
    doc has no v1 train forgery, plus paired authentics of the test forgeries.
    The full official set is kept only for zero-shot baselines (paper comparison).
    """
    f, a = df["role"] == "forged", df["role"] == "authentic"
    v1, v2 = df["version"] == "v1", df["version"] == "v2"
    test = df["official_split"] == "test"

    v1_test_forged = df[v1 & f & test]
    v2_test_forged = df[v2 & f & test]
    v1_train_forged_docs = set(df[v1 & f & ~test].doc_id) - set(v1_test_forged.doc_id) - set(v2_test_forged.doc_id)

    # Negatives: "paired" = the authentic image of the same document as each test forgery.
    first_auth = df[a].drop_duplicates("doc_id").set_index("doc_id")["path"]

    def paired(forged):
        return sorted({first_auth[d] for d in forged.doc_id if d in first_auth.index})

    official_auth = df[v1 & a & test]
    clean_auth = sorted(set(official_auth[~official_auth.doc_id.isin(v1_train_forged_docs)].path)
                        | set(paired(v1_test_forged)))
    test_paths = set(v1_test_forged.path) | set(v2_test_forged.path) | set(clean_auth) | set(paired(v2_test_forged))
    test_docs = set(df[df.path.isin(test_paths)].doc_id)

    # Train/val pool: v1 TrainingSet forgeries + any v1 authentic whose doc is not in a test.
    pool = df[v1 & (df["official_split"] == "train") & f | (v1 & a)]
    pool = pool[~pool.doc_id.isin(test_docs)]
    docs = np.array(sorted(pool.doc_id.unique()))
    rng = np.random.default_rng(SEED)
    # stratify val by source dataset of the doc (authentic-only docs -> "unknown")
    src = pool.dropna(subset=["source_dataset"]).groupby("doc_id")["source_dataset"].first()
    val_docs = set()
    for s in sorted(set(src.reindex(docs).fillna("unknown"))):
        group = [d for d in docs if src.get(d, "unknown") == s]
        rng.shuffle(group)
        val_docs |= set(group[: int(round(len(group) * val_frac))])

    def lst(sub):
        return sorted(sub["path"].tolist())

    tr = pool[~pool.doc_id.isin(val_docs)]
    va = pool[pool.doc_id.isin(val_docs)]
    v2_train = df[v2 & f & ~test & ~df.doc_id.isin(test_docs)]  # few-shot pool (plan B2)
    return {
        "seed": SEED,
        "train": {"forged": lst(tr[tr.role == "forged"]), "authentic": lst(tr[tr.role == "authentic"])},
        "val": {"forged": lst(va[va.role == "forged"]), "authentic": lst(va[va.role == "authentic"])},
        "test_v1": {
            "forged": lst(v1_test_forged),
            "authentic_official": lst(official_auth),  # zero-shot only: leaks into train docs
            "authentic_clean": clean_auth,
            "authentic_paired": paired(v1_test_forged),
        },
        "test_v2": {"forged": lst(v2_test_forged), "authentic_paired": paired(v2_test_forged)},
        "v2_train_pool": {"forged": lst(v2_train), "authentic_paired": paired(v2_train)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--thumb", type=int, default=64)
    ap.add_argument("--thr-exact", type=float, default=1.0, help="coarse RMS below which pixels are identical")
    ap.add_argument("--thr-coarse", type=float, default=8.0, help="coarse RMS candidate cut for the fine check")
    ap.add_argument("--min-corr", type=float, default=0.9, help="fine weighted correlation for same doc")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    df = collect_rows(args.root)
    print(f"{len(df)} images; reading pixels with {args.workers} workers ...")
    jobs = [(p, m, args.thumb) for p, m in zip(df["path"], df["mask_path"])]
    with ProcessPoolExecutor(args.workers) as ex:
        info = list(ex.map(read_image, jobs, chunksize=16))
    thumbs = np.stack([r.pop("thumb") for r in info]).reshape(len(df), -1)
    fine = np.stack([r.pop("fine") for r in info]).astype(np.float32)
    df = pd.concat([df, pd.DataFrame(info)], axis=1)

    D = pairwise_rms(thumbs, thumb_weights(df, args.thumb))
    Wf = thumb_weights(df, FINE).reshape(len(df), FINE, FINE)
    links = find_links(df, D, fine, Wf, args.thr_exact, args.thr_coarse, args.min_corr)
    links.assign(path_i=df.path.values[links.i], path_j=df.path.values[links.j])          .to_csv(args.out / "doc_links.csv", index=False)  # audit trail for the notebook
    df["doc_id"] = assign_doc_ids(len(df), links)
    print("links by rule:", links["rule"].value_counts().to_dict())

    sizes = df.groupby("doc_id").size()
    print(f"{df.doc_id.nunique()} docs; largest cluster sizes: {sizes.nlargest(5).tolist()}")

    df.drop(columns=["bbox"]).assign(bbox=df["bbox"].map(lambda b: json.dumps(b) if isinstance(b, list) else "")) \
      .to_csv(args.out / "index.csv", index=False)
    splits = make_splits(df, args.val_frac)
    splits["params"] = {"thumb": args.thumb, "fine": FINE, "thr_exact": args.thr_exact,
                        "thr_coarse": args.thr_coarse, "min_corr": args.min_corr, "val_frac": args.val_frac}
    with open(args.out / "splits.json", "w") as fh:
        json.dump(splits, fh, indent=1)
    for k, v in splits.items():
        if isinstance(v, dict) and k != "params":
            print(k, {kk: len(vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
