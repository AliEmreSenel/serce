#!/bin/sh
# Download Serce model files from Hugging Face using curl and Python (or jq).
# Usage: scripts/download_model.sh [DIR] [--fast] [--quant] [--no-asr]
set -eu

REPO="${SERCE_HF_REPO:-aliemresenel/serce}"
BASE="${SERCE_HF_BASE_URL:-https://huggingface.co}"
BASE="${BASE%/}"
DIR="${SERCE_MODEL_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/serce/models}"
NO_ASR=0
FAST=0
QUANT=0
for arg; do
    case "$arg" in
        --no-asr) NO_ASR=1 ;;
        --fast) FAST=1 ;;
        --quant) QUANT=1 ;;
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
    FILES=$(python3 - "$MANIFEST" "$NO_ASR" "$FAST" "$QUANT" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
no_asr, fast, quant = sys.argv[2] == "1", sys.argv[3] == "1", sys.argv[4] == "1"
if fast:
    groups = ["fast_quant" if quant else "fast"]
else:
    groups = ["tts_quant" if quant else "tts", "voices"]
if not no_asr:
    groups.append("asr_quant" if quant else "asr")
for g in groups:
    for rel in m.get(g, []):
        print(rel)
PY
)
else
    if [ "$FAST" -eq 1 ]; then
        if [ "$QUANT" -eq 1 ]; then
            FILES="tr/serce-tr-q.weights"
        else
            FILES="tr/serce-tr.weights"
        fi
        for v in woman-1 woman-2 woman-3 woman-4 woman-5 woman-6 man-1 man-2 man-3 man-4 man-5; do
            FILES="$FILES tr/voices/$v.bin"
        done
    else
        if [ "$QUANT" -eq 1 ]; then
            FILES="serce-q.weights"
        else
            FILES="serce.weights"
        fi
        FILES="$FILES lexicon.tsv cmudict.LICENSE voices/woman-1.bin voices/woman-2.bin voices/woman-3.bin voices/man-1.bin"
    fi
    if [ "$NO_ASR" -eq 0 ]; then
        if [ "$QUANT" -eq 1 ]; then
            FILES="$FILES serce-asr-q.weights"
        else
            FILES="$FILES serce-asr.weights"
        fi
    fi
fi

for rel in $FILES; do
    fetch "$rel"
done
echo "Done. Models stored in $DIR"
