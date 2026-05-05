#!/bin/bash
# Build an anonymized supplementary archive for NeurIPS double-blind submission.
# Excludes: .git history, wandb logs (contain user email), local outputs/loggings,
# python caches, and any venv directories.
#
# Usage: bash scripts_prep_submission.sh [OUTPUT.tar.gz]
set -eu

OUT=${1:-/tmp/RARe_supplementary.tar.gz}
ROOT=$(cd "$(dirname "$0")" && pwd)
NAME=$(basename "$ROOT")

cd "$(dirname "$ROOT")"

tar --exclude=".git" \
    --exclude="wandb" \
    --exclude="outputs" \
    --exclude="logging" \
    --exclude="logs" \
    --exclude="__pycache__" \
    --exclude="*.pyc" \
    --exclude="*.log" \
    --exclude="MASTER.log" \
    --exclude="*master.log" \
    --exclude="venv*" \
    --exclude=".venv*" \
    --exclude=".DS_Store" \
    --exclude="texput.log" \
    -czf "$OUT" "$NAME"

echo "Wrote $OUT"
echo "Sanity check (should print 0 hits):"
tar -tzf "$OUT" | grep -E "wandb|\.git|outputs|logging|__pycache__|venv" | head -5 || true

# Also scan the contents for any identifier strings (best effort).
TMPDIR=$(mktemp -d)
tar -xzf "$OUT" -C "$TMPDIR"
echo "Scanning for identifier strings in archive contents..."
grep -rEn "narame7|sangkiko|marumaru|illuminare|funny-rl" "$TMPDIR" 2>/dev/null \
    | head -20 \
    || echo "  none found"
rm -rf "$TMPDIR"
