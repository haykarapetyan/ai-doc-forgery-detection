"""Download the trained checkpoints from the GitHub release into models/ and check their sha256.

    python scripts/download_weights.py              # release v1.0 -> models/
    python scripts/download_weights.py --tag v1.0 --out models

The files are GitHub release assets. For a public repository they are fetched anonymously; for a
private one a token with read access is needed: GITHUB_TOKEN / GH_TOKEN, or a logged-in GitHub CLI
(`gh auth login`), which is picked up automatically.
Standard library only, so it works before `pip install -r requirements.txt`.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "haykarapetyan/ai-doc-forgery-detection"
# file -> sha256; written when the release was made, so a broken or swapped file is caught
FILES = {
    "segformer_b2.pt": "f100f32e5dcc305203e8570dd33a8cb7cc3db3e7c1fa1d565ef2b532979598fe",
    "segformer_b2_aug.pt": "1ef400858e89bab3578257edb246f124b6c86507686aff6ce6f617908e610ae3",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def token() -> str | None:
    t = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if t or not shutil.which("gh"):
        return t
    r = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
    return r.stdout.strip() or None if r.returncode == 0 else None


def request(url: str, tok: str | None, accept: str):
    headers = {"Accept": accept, "User-Agent": "download-weights"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1.0")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "models")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    todo = [f for f, h in FILES.items() if not ((args.out / f).exists() and sha256(args.out / f) == h)]
    if not todo:
        print(f"all checkpoints present and verified in {args.out}")
        return 0
    tok = token()
    try:  # the API lists the assets of public and (with a token) private releases alike
        with request(f"https://api.github.com/repos/{REPO}/releases/tags/{args.tag}", tok, "application/vnd.github+json") as r:
            assets = {a["name"]: a["url"] for a in json.load(r)["assets"]}
    except urllib.error.HTTPError as e:
        print(f"cannot read release {args.tag} of {REPO}: HTTP {e.code}. "
              "If the repository is private, set GITHUB_TOKEN or run `gh auth login`.")
        return 1
    for f in todo:
        if f not in assets:
            print(f"{f} is not an asset of release {args.tag}")
            return 1
        dst, tmp = args.out / f, args.out / (f + ".part")
        print(f"downloading {f} ...", flush=True)
        with request(assets[f], tok, "application/octet-stream") as r, open(tmp, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
        got = sha256(tmp)
        if got != FILES[f]:
            tmp.unlink()
            print(f"{f}: sha256 mismatch ({got}), file removed")
            return 1
        tmp.replace(dst)
        print(f"  {dst} ({dst.stat().st_size / 1e6:.0f} MB, sha256 ok)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
