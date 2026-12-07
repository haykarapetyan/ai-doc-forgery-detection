#!/usr/bin/env bash
# TruFor baseline setup (gitignored third_party/): code at commit ae54475 + official weights, MD5-checked.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d third_party/TruFor ] || git clone -q https://github.com/grip-unina/TruFor third_party/TruFor
git -C third_party/TruFor checkout -q ae54475
D=third_party/TruFor/test_docker
[ -f $D/weights/trufor.pth.tar ] && { echo "weights present"; exit 0; }
TMP=$(mktemp -d)
for i in 1 2 3 4 5 6; do
    curl -sSL --connect-timeout 30 -o "$TMP/w.zip" https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip && break
    echo "download failed (try $i)"; sleep 30
done
[ -s "$TMP/w.zip" ] || { echo "ERROR: weights not downloaded"; exit 1; }
echo "7bee48f3476c75616c3c5721ab256ff8  $TMP/w.zip" | md5sum -c -
unzip -q -o "$TMP/w.zip" -d "$TMP/x"
mkdir -p $D/weights
find "$TMP/x" -name trufor.pth.tar -exec mv {} $D/weights/ \;
rm -rf "$TMP"
ls -la $D/weights/trufor.pth.tar
