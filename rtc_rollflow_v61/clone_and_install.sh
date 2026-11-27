#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DEST=${1:?Usage: clone_and_install.sh /path/to/new-workspace [--official-reference]}
REF=${2:-}
if [[ -n "$REF" && "$REF" != --official-reference ]]; then echo 'Unknown second argument' >&2; exit 2; fi
mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)
for name in open-rail openpi-v6; do
  if [[ -e "$DEST/$name" ]]; then echo "Refusing to overwrite $DEST/$name" >&2; exit 1; fi
done
if [[ "$REF" == --official-reference ]]; then
  if [[ -e "$DEST/openpi-upstream-reference" ]]; then echo 'Official reference exists' >&2; exit 1; fi
  git clone https://github.com/Physical-Intelligence/openpi.git "$DEST/openpi-upstream-reference"
fi
# Actual base: RTC-capable fork, not official main. Pin the V4-compatible revision.
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/dexteleop/openpi.git "$DEST/openpi-v6"
git -C "$DEST/openpi-v6" checkout b884818d0f678410b7164f05e541058a9a1efde6
git -C "$DEST/openpi-v6" apply --check "$HERE/openpi_v61.patch"
git -C "$DEST/openpi-v6" apply "$HERE/openpi_v61.patch"
git -C "$DEST/openpi-v6" submodule update --init --recursive
git clone https://github.com/CMCC-TAO/open-rail.git "$DEST/open-rail"
python "$HERE/install_open_rail.py" --repo "$DEST/open-rail" --dry-run
python "$HERE/install_open_rail.py" --repo "$DEST/open-rail"
printf '\nRTC backend: %s\nRAIL: %s\n' "$DEST/openpi-v6" "$DEST/open-rail"
printf 'Next: set dataset/FPS in config.py, uv sync, rolling_torch_preflight.py --weights PATH --forward. See README.md.\n'
