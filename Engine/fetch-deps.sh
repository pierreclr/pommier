#!/bin/sh
# Fetches mlx-swift-lm at the pinned revision (pull request 870, Qwen 4 MoE) and applies
# Pommier's "slice of layers" patch. The result goes to .deps/ (outside the repository).
set -eu
cd "$(dirname "$0")"
REVISION=e6f025a
if [ ! -d .deps/mlx-swift-lm/.git ]; then
    mkdir -p .deps
    git clone -q https://github.com/ml-explore/mlx-swift-lm.git .deps/mlx-swift-lm
fi
cd .deps/mlx-swift-lm
git fetch -q origin pull/870/head
git checkout -q --force "$REVISION"
git apply ../../patches/qwen4-stage.patch
echo "mlx-swift-lm $REVISION + qwen4-stage.patch"
