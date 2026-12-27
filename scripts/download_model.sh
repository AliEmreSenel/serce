#!/bin/sh
# Download Serce model files from Hugging Face using curl and Python (or jq).
# Usage: scripts/download_model.sh [DIR] [--fast] [--no-asr]
set -eu

REPO="${SERCE_HF_REPO:-aliemresenel/serce}"
BASE="${SERCE_HF_BASE_URL:-https://huggingface.co}"
BASE="${BASE%/}"
DIR="${SERCE_MODEL_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/serce/models}"
NO_ASR=0
FAST=0
for arg; do
    case "$arg" in
        --no-asr) NO_ASR=1 ;;
        --fast) FAST=1 ;;
        -*) echo "unknown option $arg" >&2; exit 2 ;;
        *) DIR="$arg" ;;
    esac
done

mkdir -p "$DIR/voices"
MANIFEST="$DIR/manifest.json"
echo "Fetching manifest from $BASE/$REPO/resolve/main/manifest.json"
curl -fsSL --retry 2 -o "$MANIFEST.part" "$BASE/$REPO/resolve/main/manifest.json"
mv "$MANIFEST.part" "$MANIFEST"

fetch() {
    rel="$1"
    dest="$DIR/$rel"
    mkdir -p "$(dirname "$dest")"
    echo "Downloading $rel..."
    curl -fL --progress-bar --retry 2 -o "$dest.part" "$BASE/$REPO/resolve/main/$rel"
    mv "$dest.part" "$dest"
}

if command -v python3 >/dev/null 2>&1; then
    FILES=$(python3 - "$MANIFEST" "$NO_ASR" "$FAST" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
groups = (["fast"] if sys.argv[3] == "1" else ["tts", "voices"]) + ([] if sys.argv[2] == "1" else ["asr"])
for g in groups:
    for rel in m.get(g, []):
        print(rel)
PY
)
else
    FILES="serce.weights lexicon.tsv cmudict.LICENSE voices/woman-1.bin voices/woman-2.bin voices/woman-3.bin voices/man-1.bin"
    if [ "$FAST" -eq 1 ]; then
        FILES="tr/serce-tr.weights"
        for v in woman-1 woman-2 woman-3 woman-4 woman-5 woman-6 man-1 man-2 man-3 man-4 man-5; do
            FILES="$FILES tr/voices/$v.bin"
        done
    fi
    if [ "$NO_ASR" -eq 0 ]; then
        FILES="$FILES serce-asr.weights"
    fi
fi

for rel in $FILES; do
    fetch "$rel"
done
echo "Done. Models stored in $DIR"
