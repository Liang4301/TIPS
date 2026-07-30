#!/bin/bash

set -euo pipefail

# ===== Config =====
REPO="abvesa/Trading-Benchmark" # owner/repo
OUTDIR="data"
TAG="v1.0.0-beta" # or e.g., v1.0.0-beta
FILES=(
  "csi300_stock.pkl"
  "csi500_stock.pkl"
  "ni225_stock.pkl"
  "sp500_stock.pkl"
)

# ===== GitHub PAT =====
github_pat=$(cat ~/.github_pat 2>/dev/null || true)
if [[ -z "${github_pat}" ]]; then
  echo "❌ No GitHub token found in ~/.github_pat"
  exit 1
fi

mkdir -p "$OUTDIR"

release_api_base="https://api.github.com/repos/${REPO}/releases"
if [[ "$TAG" == "latest" ]]; then
  echo "Resolving latest release..."
  release_json="$(curl -sS -H "Authorization: Bearer ${github_pat}" \
    "${release_api_base}/latest")"
else
  echo "Fetching release for tag: ${TAG}"
  release_json="$(curl -sS -H "Authorization: Bearer ${github_pat}" \
    "${release_api_base}/tags/${TAG}")"
fi

# Basic check
if echo "$release_json" | grep -q '"message": *"Not Found"'; then
  echo "❌ Release not found (repo/tag)."
  exit 1
fi

# ===== Resolve "latest" to a tag if needed =====
if [[ "$TAG" == "latest" ]]; then
  echo "Resolving latest release tag..."
  RELEASE_JSON=$(curl -sS \
    -H "Authorization: Bearer ${github_pat}" \
    "https://api.github.com/repos/${REPO}/releases/latest")

  TAG=$(printf "%s" "$RELEASE_JSON" |
    grep -m1 '"tag_name":' |
    sed -E 's/.*"tag_name": *"([^"]+)".*/\1/')

  if [[ -z "$TAG" ]]; then
    echo "❌ Could not resolve latest release tag"
    exit 1
  fi
  echo "Latest release tag is $TAG"
fi

# ===== Download loop =====
for FILE in "${FILES[@]}"; do
  URL="https://github.com/${REPO}/releases/download/${TAG}/${FILE}"
  echo "Downloading $FILE ..."
  wget --no-hsts -q --show-progress \
    --header="Authorization: Bearer ${github_pat}" \
    --header="Accept: application/octet-stream" \
    -O "${OUTDIR}/${FILE}" \
    "$URL" || {
    echo "❌ Failed to download ${FILE} from ${URL}"
    exit 1
  }
done

echo "✅ All files downloaded to $OUTDIR/"
