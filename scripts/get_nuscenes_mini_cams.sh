#!/usr/bin/env bash
# Download nuScenes v1.0-mini (public direct link, ~4.2 GB) and extract only the
# keyframe camera images we need, so the extract is fast and small.
#
# Usage: bash scripts/get_nuscenes_mini_cams.sh [DEST] [CAMS...]
#   DEST defaults to /content/nuscenes, CAMS default to CAM_FRONT.
#   Example: bash scripts/get_nuscenes_mini_cams.sh /content/nuscenes CAM_FRONT CAM_BACK
#
# nuScenes is under its own terms of use (non-commercial research); see https://www.nuscenes.org/terms-of-use
set -euo pipefail

DEST="${1:-/content/nuscenes}"
shift || true
CAMS=("$@")
[ ${#CAMS[@]} -eq 0 ] && CAMS=(CAM_FRONT)

mkdir -p "$DEST"
TGZ="$DEST/v1.0-mini.tgz"

if [ ! -f "$TGZ" ]; then
  echo "downloading nuScenes v1.0-mini to $TGZ"
  wget -q -c -O "$TGZ" https://www.nuscenes.org/data/v1.0-mini.tgz
fi

PATTERNS=()
for c in "${CAMS[@]}"; do PATTERNS+=("samples/$c/*"); done
echo "extracting: ${PATTERNS[*]} (+ v1.0-mini metadata)"
tar -xzf "$TGZ" -C "$DEST" --wildcards "${PATTERNS[@]}" "v1.0-mini/*"

for c in "${CAMS[@]}"; do
  n=$(ls "$DEST/samples/$c" | wc -l)
  echo "$c: $n images in $DEST/samples/$c"
done
