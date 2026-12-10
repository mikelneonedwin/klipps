#!/usr/bin/env bash
# Shallow-clone InsightFace for local research. The app itself uses the
# insightface package from pyproject.toml; this script reproduces the reference
# checkout used while implementing the FaceAnalysis wrapper.
set -euo pipefail

TARGET="${1:-$HOME/workspace/pkgs/insightface}"
mkdir -p "$(dirname "$TARGET")"
if [ -d "$TARGET/.git" ]; then
  echo "InsightFace reference already cloned at $TARGET"
  exit 0
fi
git clone --depth 1 https://github.com/deepinsight/insightface.git "$TARGET"
echo "InsightFace reference cloned at $TARGET"
