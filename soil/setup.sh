#!/usr/bin/env bash
# Prepares a fresh Linux x86_64 machine: micromamba, then the shared environment. Safe to run again.
# Afterwards: export PATH="$HOME/.soil/env/bin:$HOME/.soil/bin:$PATH"
set -euo pipefail
cd "$(dirname "$0")"
base="$HOME/.soil"
mkdir -p "$base/bin"
if [ ! -x "$base/bin/micromamba" ]; then
  # From the conda channel itself: cloud sessions reach it, and the checksum is fixed.
  file=micromamba-2.10.0-1.tar.bz2
  curl -fsSL --retry 5 -o "$base/$file" "https://conda.anaconda.org/conda-forge/linux-64/$file"
  echo "ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad  $base/$file" | sha256sum -c -
  python3 -c "import sys, tarfile; tarfile.open(sys.argv[1]).extract('bin/micromamba', sys.argv[2], filter='data')" "$base/$file" "$base"
fi
export PATH="$base/bin:$PATH" MAMBA_ROOT_PREFIX="$base/mamba"
stamp=$(sha256sum envs/python.yaml | cut -c1-12)
if [ "$(cat "$base/stamp" 2>/dev/null || true)" != "$stamp" ]; then
  rm -rf "$base/env"
  micromamba create -y -q -p "$base/env" -f envs/python.yaml
  echo "$stamp" > "$base/stamp"
fi
# Figures use this for group names in Chinese: the packaged font opens at its thinnest weight, so fix 400.
if [ ! -s "$base/fonts/NotoSansCJKsc-Regular.ttf" ]; then
  mkdir -p "$base/fonts"
  "$base/env/bin/fonttools" varLib.instancer --quiet --update-name-table -o "$base/fonts/part.ttf" \
    "$base/env/fonts/NotoSansCJKsc-VF.ttf" wght=400
  mv "$base/fonts/part.ttf" "$base/fonts/NotoSansCJKsc-Regular.ttf"
fi
"$base/env/bin/python" -c "import skbio, sklearn, networkx, statsmodels, matplotlib"
# Chinese group names in the figures.
[ -s "$base/fonts/SoilSansSC.ttf" ] || "$base/env/bin/python" community/font.py "$base/fonts/SoilSansSC.ttf"
echo 'ready: export PATH="$HOME/.soil/env/bin:$HOME/.soil/bin:$PATH" MAMBA_ROOT_PREFIX="$HOME/.soil/mamba"'
