"""Download AIForge-Doc v1 and v2 from the Hugging Face Hub.

Both datasets are gated: request access on the dataset pages first, then
export a read token as HF_TOKEN.

Usage:
    python src/download.py                # both versions -> data/raw/
    python src/download.py --only v2      # only one version
    python src/download.py --out /workspace/data/raw
    python src/download.py --only v1 --revision b8db5654e9be43b0afcc45f8d570daf8bef96d41
                                          # pin a dataset release (v1.0.0 here)

Downloads are resumable: re-running the script skips files that are already
complete, so it is safe to restart after a dropped connection.
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

DATASETS = {
    "v1": "Scam-AI/AIForge-Doc-v1",  # train + "seen generator" test
    "v2": "Scam-AI/AIForge-Doc-v2",  # main "unseen generator" test (GPT-Image-2)
}


def summarize(root: Path) -> None:
    """Print file counts per top-level folder and per extension."""
    files = [p for p in root.rglob("*") if p.is_file() and ".cache" not in p.parts]
    total_bytes = sum(p.stat().st_size for p in files)
    print(f"  {len(files)} files, {total_bytes / 1e9:.2f} GB")

    by_folder = Counter(p.relative_to(root).parts[0] for p in files)
    for folder, n in sorted(by_folder.items()):
        print(f"    {folder}: {n}")

    by_ext = Counter(p.suffix.lower() or "<none>" for p in files)
    print("  extensions: " + ", ".join(f"{e}={n}" for e, n in by_ext.most_common()))


def download(name: str, repo_id: str, out_dir: Path, token: str, workers: int, revision: str | None = None,
             target: Path | None = None) -> bool:
    target = target or out_dir / f"aiforge_{name}"
    print(f"[{name}] {repo_id}@{revision or 'main'} -> {target}")
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=target,
            revision=revision,
            token=token,
            max_workers=workers,
        )
    except GatedRepoError:
        print(f"[{name}] access denied: request access at https://huggingface.co/datasets/{repo_id}")
        return False
    except RepositoryNotFoundError:
        print(f"[{name}] repo not found or token is invalid: {repo_id}")
        return False
    except HfHubHTTPError as e:
        print(f"[{name}] HTTP error: {e}. Re-run the script to resume.")
        return False

    summarize(target)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(DATASETS), help="download only one version")
    parser.add_argument("--out", type=Path, default=Path("data/raw"), help="output directory")
    parser.add_argument("--workers", type=int, default=8, help="parallel download threads")
    parser.add_argument("--revision", help="dataset commit/tag to pin (needs --only)")
    parser.add_argument("--target", type=Path, help="exact folder for --only (default: <out>/aiforge_<name>)")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set. Create a read token at https://huggingface.co/settings/tokens")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    if (args.revision or args.target) and not args.only:
        parser.error("--revision/--target need --only")
    names = [args.only] if args.only else list(DATASETS)
    ok = [download(n, DATASETS[n], args.out, token, args.workers, args.revision, args.target) for n in names]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
