# Isaac Sim environment

Use Linux, an NVIDIA GPU supported by Isaac Sim 5.1, Python 3.11 from the official Isaac Sim 5.1 binary installation, and bubblewrap. Obtain Isaac Sim under its NVIDIA license. Do not replace it with a newer simulator when reproducing the recorded experiment.

```bash
export ISAAC_SIM_ROOT=/absolute/path/to/isaac-sim
python3 scripts/fetch_assets.py --fetch
bash scripts/setup_isaac_env.sh
python3 scripts/fetch_assets.py --check
```

The fetcher clones WBC-AGILE v1.2 at `ad4ff6ee6b38da207592b3e71dcee4c118049f6d` and IsaacLab v2.3.2 at `37ddf626871758333d6ed89cf64ad702aef127d0`, then downloads only the required public G1, teacher, character, texture, and HDR files. Downloads are checked against their saved SHA256. Run vendors before other groups when installing groups separately. Existing non-git vendor directories are rejected to protect local content; move them aside first.

The setup script installs an overlay in `.runtime/python_site`; it does not install into the Isaac Sim environment and does not copy the old virtual environment. The original venv had a hidden .pth link to a separate Conda environment. This repository eliminates it by installing PyTorch, Warp and Python dependencies explicitly. Allow about 10 GB for the overlay and download cache. `manifests/original_python_packages.json` records the selected original effective package versions. The overlay preserves those versions; the simulator-native extensions remain supplied by the licensed SDK.

PyTorch 2.7.0+cu128, torchvision 0.22.0+cu128, and Warp 1.10.1 belong to the tested training environment, and are installed explicitly. Do not let a generic TensorDict dependency install a different PyTorch build. Setup installs TensorDict with `--no-deps`, then its non-Torch dependencies explicitly. The RSL-RL implementation is the WBC-AGILE source tree (`rsl-rl-lib` metadata 2.3.3), ahead of installed packages on PYTHONPATH. The original system had unrelated RSL-RL 3.0.1 package metadata; the launcher deliberately bypassed it.

`simulation/native.py` adds the overlay to PYTHONPATH and resolves historical paths through bubblewrap. Setup creates the Lab `_isaac_sim` link and three historical release vendor links. The inspected upstream WBC checkout had no tracked modifications; the checkpoint verifier requires their exact bytes and checks upstream Git commit identity. See the simulation instructions for patch/bundle preparation and launch commands.

Three MDL files are copied from your licensed Isaac installation to the ignored local asset tree. `manifests/isaac_local_materials.json` pins their hashes. These files are not distributed in the Git repository. A mismatch means the installed SDK material build differs from the original.

Custom room geometry, room-scan photographs, photograph-derived textures, and project checkpoints require a separately supplied local data bundle, which is not included in this public repository. No public URL exists for these project outputs. Confirm the owner's permission before privately sharing that bundle. NVIDIA character/robot assets retain their upstream terms; publication of this code does not grant additional rights to them. Public sources and unresolved ownership are recorded in `docs/EXTERNAL_ASSETS_AUDIT.json`.

Setup runs no Kit session, simulation, or training. Native validation requires launching the simulation separately; installation alone does not prove physical equivalence.
