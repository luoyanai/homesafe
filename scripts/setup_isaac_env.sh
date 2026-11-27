#!/usr/bin/env bash
# Install into this repository only; never pip-install into Isaac Sim itself.
set -euo pipefail
unset PYTHONEXE
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ISAAC_SIM_ROOT:?Set ISAAC_SIM_ROOT to an official Isaac Sim 5.1 installation}"
isaac_root="$(realpath "$ISAAC_SIM_ROOT")"
[[ -x "$isaac_root/python.sh" ]] || { echo 'Isaac Sim python.sh missing' >&2; exit 1; }
archive_root="$repo_root/simulation/archive/saferobot"
vendor_root="$archive_root/training/vendor"
python3 "$repo_root/scripts/fetch_assets.py" --check --groups vendors
mkdir -p "$repo_root/.runtime/python_site"
"$isaac_root/python.sh" -m pip install --target "$repo_root/.runtime/python_site" --upgrade torch==2.7.0+cu128 torchvision==0.22.0+cu128 numpy==1.26.4 pillow==12.2.0 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
"$isaac_root/python.sh" -m pip install --target "$repo_root/.runtime/python_site" --upgrade --no-deps warp-lang==1.10.1
# Only these two overlay packages need special handling: resolving TensorDict's
# generic torch dependency could replace the explicitly pinned CUDA torch build.
"$isaac_root/python.sh" -m pip install --target "$repo_root/.runtime/python_site" --upgrade --no-deps numpy==1.26.4 tensordict==0.8.3
"$isaac_root/python.sh" -m pip install --target "$repo_root/.runtime/python_site" --upgrade -r "$repo_root/configs/isaac_overlay_requirements.txt"
python3 - "$repo_root" "$isaac_root" <<'PY'
import hashlib,json,os,sys
from pathlib import Path
root,isaac=map(Path,sys.argv[1:]);archive=root/'simulation/archive/saferobot';vendor=archive/'training/vendor'
def link(path,target):
    if path.is_symlink():path.unlink()
    elif path.exists():raise SystemExit(f'Refusing to replace existing path: {path}')
    path.parent.mkdir(parents=True,exist_ok=True);path.symlink_to(os.path.relpath(target,path.parent))
link(vendor/'IsaacLab/_isaac_sim',isaac)
for name in ['20261112_loaded_walk_v8_upper593_adapt','20261117_human_protection_rsi_pilot_v2','20261117_human_protection_boundary_eval_v5']:
    link(archive/'training/releases'/name/'saferobot/training/vendor',vendor)
manifest=json.loads((root/'manifests/isaac_local_materials.json').read_text())
for item in manifest:
    source=isaac/item['installation_path'];dest=archive/item['archive_path']
    if not source.is_file():raise SystemExit(f'Missing SDK material: {source}')
    content=source.read_bytes()
    if hashlib.sha256(content).hexdigest()!=item['sha256']:raise SystemExit(f'Isaac material SHA256 mismatch: {source}; use matching Isaac Sim 5.1 build')
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(content)
PY
printf '%s\n' 'Repository Python overlay and vendor links ready. Use simulation/native.py; no Kit or training was started.'
