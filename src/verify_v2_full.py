"""Cross-check the pixel-recovered documents against the official v2 source mapping.

Uses the full v2 package (AIForge-Doc-v2.0.zip unzipped into data/), which adds
authentic images and source_mapping.csv (original source file per spec).

Checks:
  A. HF forged images / masks are byte-identical to the package copies.
  B. authentic_sha256 in source_mapping.csv matches the files.
  C. Agreement of our doc_id with the source file (pairwise over v2 specs).
  D. Leaks: does any train/val image share a source file or identical pixels
     with a test image?
  E. Full resolution: v2 authentic vs v1 authentic of the same document,
     everywhere and outside the v2 mask; v2 forged vs v2 authentic outside the mask.

    python src/verify_v2_full.py
Writes results/v2_full_check.json.
"""

import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

FULL = Path("data/AIForge-Doc-v2.0")
HF_V2 = Path("data/raw/aiforge_v2")


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def pixel_sha(arr: np.ndarray) -> str:
    return hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()


def source_key(r) -> str:
    """Identity of the original source file, as given by source_mapping.csv."""
    parts = [r.source_dataset, r.source_split, r.source_index, r.source_file]
    return ":".join("" if pd.isna(p) else str(p) for p in parts)


def compare_job(job):
    """Full-resolution comparisons for one v2 spec."""
    spec, auth2, forged2, mask2, v1_candidates = job
    a2 = load_rgb(auth2)
    out = {"spec_id": spec, "v2_auth_pixel_sha": pixel_sha(a2), "shape": a2.shape[:2]}

    m = np.asarray(Image.open(mask2).convert("L")) > 127
    f2 = load_rgb(forged2)
    out["forged_vs_auth_outside_mask_diff_px"] = int((np.any(f2 != a2, axis=2) & ~m).sum())
    out["forged_vs_auth_inside_mask_diff_px"] = int((np.any(f2 != a2, axis=2) & m).sum())

    best = None
    for c in v1_candidates:
        a1 = load_rgb(c)
        if a1.shape != a2.shape:
            rec = {"path": c, "same_shape": False, "shape": a1.shape[:2]}
        else:
            diff = np.any(a1 != a2, axis=2)
            rec = {"path": c, "same_shape": True, "diff_px": int(diff.sum()),
                   "diff_px_outside_mask": int((diff & ~m).sum()),
                   "max_abs_diff": int(np.abs(a1.astype(np.int16) - a2).max())}
        key = (not rec["same_shape"], rec.get("diff_px", 1 << 62))
        if best is None or key < best[0]:
            best = (key, rec)
    out["v1_best"] = best[1] if best else None
    out["n_v1_candidates"] = len(v1_candidates)
    return out


def hash_job(path):
    return path, pixel_sha(load_rgb(path))


def main():
    df = pd.read_csv("data/index.csv", dtype={"spec_id": str})
    splits = json.load(open("data/splits.json"))
    sm = pd.read_csv(FULL / "source_mapping.csv", dtype=str)
    sm["key"] = [source_key(r) for r in sm.itertuples()]
    report = {}

    # ---- A. HF copies identical to the package
    pairs = [(HF_V2 / p, FULL / p) for col in ("forged", "mask") for p in sm[col]]
    with ProcessPoolExecutor() as ex:
        sha_hf = list(ex.map(file_sha, [a for a, _ in pairs], chunksize=32))
        sha_full = list(ex.map(file_sha, [b for _, b in pairs], chunksize=32))
    report["A_hf_equals_package"] = {"files": len(pairs), "identical": int(sum(a == b for a, b in zip(sha_hf, sha_full)))}

    # ---- B. authentic sha256 as published
    with ProcessPoolExecutor() as ex:
        auth_sha = list(ex.map(file_sha, [FULL / p for p in sm.authentic], chunksize=32))
    report["B_authentic_sha256_matches"] = int(sum(a == b for a, b in zip(auth_sha, sm.authentic_sha256)))
    report["B_verified_flag_true"] = int((sm.verified == "True").sum())

    # ---- C. doc_id vs source file, pairwise over the 3066 v2 specs
    v2f = df[(df.version == "v2") & (df.role == "forged")].set_index("spec_id")
    sm["doc_id"] = v2f.loc[sm.spec_id, "doc_id"].values
    keys_per_spec = Counter(sm.key)
    report["C_source_files"] = {"specs": len(sm), "distinct_source_files": len(keys_per_spec),
                                "files_with_>1_spec": sum(v > 1 for v in keys_per_spec.values())}
    same_key_same_doc = same_key_diff_doc = diff_key_same_doc = 0
    for _, g in sm.groupby("key"):
        for a, b in combinations(g.doc_id, 2):
            same_key_same_doc += a == b
            same_key_diff_doc += a != b
    for _, g in sm.groupby("doc_id"):
        for a, b in combinations(g.key, 2):
            diff_key_same_doc += a != b
    report["C_pairs"] = {"same_file_same_doc": int(same_key_same_doc),
                         "same_file_split_into_different_docs": int(same_key_diff_doc),
                         "different_files_merged_into_one_doc": int(diff_key_same_doc)}

    # ---- E (+ pixel hashes for D). Full-resolution comparisons, one job per v2 spec
    v1_auth = df[(df.version == "v1") & (df.role == "authentic")]
    v1_by_doc = v1_auth.groupby("doc_id").path.apply(list).to_dict()
    jobs = [(r.spec_id, str(FULL / r.authentic), str(FULL / r.forged), str(FULL / r.mask), v1_by_doc.get(r.doc_id, []))
            for r in sm.itertuples()]
    with ProcessPoolExecutor() as ex:
        comp = list(ex.map(compare_job, jobs, chunksize=4))
        v1_hash = dict(ex.map(hash_job, v1_auth.path, chunksize=16))
    comp = pd.DataFrame(comp)

    best = comp.v1_best
    has_v1 = best.notna()
    same_shape = has_v1 & best.map(lambda b: bool(b and b["same_shape"]))
    identical = same_shape & best.map(lambda b: bool(b and b.get("diff_px") == 0))
    ident_out = same_shape & best.map(lambda b: bool(b and b.get("diff_px_outside_mask") == 0))
    report["E_v2_auth_vs_v1_auth"] = {
        "specs": len(comp),
        "no_v1_authentic_in_doc": int((~has_v1).sum()),
        "only_different_resolution_v1": int((has_v1 & ~same_shape).sum()),
        "same_shape": int(same_shape.sum()),
        "pixel_identical": int(identical.sum()),
        "identical_outside_mask": int(ident_out.sum()),
        "differs_outside_mask": int((same_shape & ~ident_out).sum()),
    }
    differ = comp[same_shape & ~ident_out]
    if len(differ):
        d = differ.v1_best.map(lambda b: b["diff_px_outside_mask"])
        mx = differ.v1_best.map(lambda b: b["max_abs_diff"])
        report["E_differs_detail"] = {"diff_px_outside_mask_median": float(d.median()), "max_abs_diff_max": int(mx.max()),
                                      "examples": differ.spec_id.head(5).tolist()}
    report["E_v2_forged_vs_v2_auth"] = {
        "identical_outside_mask": int((comp.forged_vs_auth_outside_mask_diff_px == 0).sum()),
        "differs_inside_mask": int((comp.forged_vs_auth_inside_mask_diff_px > 0).sum()),
    }

    # ---- D. leaks via source file or identical pixels
    spec2key = dict(zip(sm.spec_id, sm.key))
    v2_hash_to_key = dict(zip(comp.v2_auth_pixel_sha, comp.spec_id.map(spec2key)))
    v2_bbox = df[(df.version == "v2") & (df.role == "forged")].set_index("spec_id").bbox.to_dict()

    def key_of(row):
        if row.version == "v2":
            return spec2key.get(row.spec_id)
        if row.role == "forged":  # v1 forgery: same spec (and bbox, spec_ids are reused) as a v2 one
            return spec2key.get(row.spec_id) if v2_bbox.get(row.spec_id) == row.bbox else None
        return v2_hash_to_key.get(v1_hash.get(row.path))  # v1 authentic: identical pixels to a v2 authentic

    df["source_key"] = [key_of(r) for r in df.itertuples()]
    df["pixel_sha"] = df.path.map(v1_hash)  # v1 authentics
    v2a = (df.version == "v2") & (df.role == "authentic")
    df.loc[v2a, "pixel_sha"] = df.loc[v2a, "spec_id"].map(dict(zip(comp.spec_id, comp.v2_auth_pixel_sha)))
    paths = lambda names: {p for n in names for v in splits[n].values() for p in v}
    trainval = df[df.path.isin(paths(["train", "val"]))]
    tests = df[df.path.isin(paths(["test_v1", "test_v2"]) - set(splits["test_v1"]["authentic_official"]))]
    report["D_leaks"] = {
        "trainval_images_with_known_source": int(trainval.source_key.notna().sum()),
        "test_images_with_known_source": int(tests.source_key.notna().sum()),
        "shared_source_files": len(set(trainval.source_key.dropna()) & set(tests.source_key.dropna())),
        "shared_identical_pixels": len(set(trainval.pixel_sha.dropna()) & set(tests.pixel_sha.dropna())),
        "shared_doc_ids": len(set(trainval.doc_id) & set(tests.doc_id)),
    }

    Path("results").mkdir(exist_ok=True)
    json.dump(report, open("results/v2_full_check.json", "w"), indent=1, default=str)
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
