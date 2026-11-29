#!/usr/bin/env bash
# Fetch the Kubernetes documentation corpus (content/en/docs only) at a pinned commit.
# Source: https://github.com/kubernetes/website  (docs licensed CC BY 4.0, see DATA_LICENSE.md)
set -euo pipefail

K8S_WEBSITE_COMMIT="${K8S_WEBSITE_COMMIT:-38552b318453cbf9e282f36262a6f163bb7a8017}"
DEST="${1:-data/raw/website}"

if [ -d "$DEST/content/en/docs" ] && [ "$(git -C "$DEST" rev-parse HEAD 2>/dev/null || true)" = "$K8S_WEBSITE_COMMIT" ]; then
  echo "corpus already present at $K8S_WEBSITE_COMMIT"
  exit 0
fi

rm -rf "$DEST"
mkdir -p "$DEST"
git -C "$DEST" init -q
git -C "$DEST" remote add origin https://github.com/kubernetes/website.git
git -C "$DEST" config core.sparseCheckout true
git -C "$DEST" sparse-checkout init --no-cone
git -C "$DEST" sparse-checkout set '/content/en/docs/**/*.md'
git -C "$DEST" fetch -q --depth 1 --filter=blob:none origin "$K8S_WEBSITE_COMMIT"
git -C "$DEST" checkout -q FETCH_HEAD
echo "fetched kubernetes/website@$(git -C "$DEST" rev-parse HEAD)"
echo "markdown files: $(find "$DEST/content/en/docs" -name '*.md' | wc -l | tr -d ' ')"
