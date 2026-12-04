"""Drop the v1.0.0 entries that AIForge-Doc v1.0.1 removed, without rebuilding the splits.

The authors re-released v1 as 1.0.1 (2026-12-01) and listed 91 v1.0.0 entries they
removed (no-op forgeries, SROIE duplicate scans, originals that do not match or could
not be recovered) in `removed_in_v1.0.1.csv`. We keep v1.0.0 files, splits and verified
pairs, and only take this list from 1.0.1:

- the removed forgery leaves every split list;
- its verified negative (from data/pairs.csv) leaves the `authentic` list of that split,
  unless it is also the verified negative of a forgery that stays (keeps pairs balanced,
  and the negative of a duplicate SROIE scan is the same duplicate).

Unverified / official negative lists are left as they are (zero-shot and ablation only).
The script is idempotent: it records what it removed under splits["v1_errata"].

Usage:
    python src/apply_v1_errata.py --removed data/raw/aiforge_v1.0.1/removed_in_v1.0.1.csv
"""

import argparse
import json

import pandas as pd

V1_ROOT = "data/raw/aiforge_v1"
SPLIT_DIR = {"training": "TrainingSet", "testing": "TestingSet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--removed", required=True)
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--pairs", default="data/pairs.csv")
    args = ap.parse_args()

    rem = pd.read_csv(args.removed, dtype=str)
    rem["path"] = [f"{V1_ROOT}/{SPLIT_DIR[s]}/images/{i}.png" for s, i in zip(rem["v1.0.0_split"], rem["v1.0.0_new_id"])]
    removed = set(rem["path"])
    reason = dict(zip(rem["path"], rem["reason"]))

    pairs = pd.read_csv(args.pairs)
    neg_of = dict(zip(pairs.forged, pairs.authentic))
    splits = json.load(open(args.splits))
    if "v1_errata" in splits:
        print("already applied:", {k: len(v) for k, v in splits["v1_errata"]["removed"].items()})
        return

    log, summary = {}, {}
    for name, s in splits.items():
        if not isinstance(s, dict) or "forged" not in s:
            continue
        gone = [p for p in s["forged"] if p in removed]
        if not gone:
            continue
        keep = [p for p in s["forged"] if p not in removed]
        kept_negs = {neg_of[p] for p in keep if p in neg_of}
        drop_negs = {neg_of[p] for p in gone if p in neg_of} - kept_negs
        before = (len(s["forged"]), len(s.get("authentic", [])))
        s["forged"] = keep
        if "authentic" in s:
            s["authentic"] = [p for p in s["authentic"] if p not in drop_negs]
        log[name] = sorted(gone) + sorted(drop_negs)
        summary[name] = {"forged": f"{before[0]} -> {len(keep)}", "authentic": f"{before[1]} -> {len(s.get('authentic', []))}",
                         "reasons": pd.Series([reason[p] for p in gone]).str.split(":").str[0].value_counts().to_dict()}

    not_in_splits = removed - {p for v in log.values() for p in v}
    splits["v1_errata"] = {"source": "AIForge-Doc v1.0.1 removed_in_v1.0.1.csv", "removed": log,
                           "not_in_any_split": sorted(not_in_splits)}
    json.dump(splits, open(args.splits, "w"), indent=1)
    for k, v in summary.items():
        print(k, v)
    print(f"{len(not_in_splits)} removed entries were not in any split (already dropped by our doc split)")


if __name__ == "__main__":
    main()
