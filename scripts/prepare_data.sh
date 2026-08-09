#!/bin/bash

set -euo pipefail

# ===== Config =====
REPO="Abner0803/Trading-Benchmark-raw" # Hugging Face dataset repo
REVISION="main"                        # branch, tag or commit sha
SUBDIR="train"                         # path prefix inside the dataset repo
OUTDIR="data"
FILES=(
  "csi300_stock.pkl"
  "csi500_stock.pkl"
  "ni225_stock.pkl"
  "sp500_stock.pkl"
)

# ===== Hugging Face token (optional: the dataset is public) =====
hf_token="${HF_TOKEN:-$(cat ~/.hf_token 2>/dev/null || true)}"
auth_header=()
if [[ -n "${hf_token}" ]]; then
  auth_header=(--header="Authorization: Bearer ${hf_token}")
fi

mkdir -p "$OUTDIR"

# ===== Download loop =====
for FILE in "${FILES[@]}"; do
  URL="https://huggingface.co/datasets/${REPO}/resolve/${REVISION}/${SUBDIR}/${FILE}?download=true"
  echo "Downloading $FILE ..."
  wget --no-hsts -q --show-progress \
    ${auth_header[@]+"${auth_header[@]}"} \
    -O "${OUTDIR}/${FILE}" \
    "$URL" || {
    rm -f "${OUTDIR}/${FILE}"
    echo "❌ Failed to download ${FILE} from ${URL}"
    exit 1
  }
done

echo "✅ All files downloaded to $OUTDIR/"
