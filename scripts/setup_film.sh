#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 -m venv "$repo_root/.venv-film"
"$repo_root/.venv-film/bin/python" -m pip install -r "$repo_root/configs/render_requirements.txt"
"$repo_root/.venv-film/bin/python" -c 'import PIL, numpy, shutil; assert shutil.which("ffmpeg") and shutil.which("ffprobe"), "Install ffmpeg first"; print("Film dependencies ready; recordings are generated later by scripts/reproduce.py")'
