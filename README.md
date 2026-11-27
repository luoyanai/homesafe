# HomeSafe: Learning from Humanoid Failures

Source release of the **SAFE-RSI** household recovery experiment shown on [Yan Luo's project website](https://luoyanai.github.io/#projects). The project studies how consequences for a person, surrounding objects, and the robot can guide recovery learning in a simulated Unitree G1 task.

This repository contains the task, protective controller, recovery-state reuse (RSI), PPO training, evaluation, and video-production code. **It is a code-only release.** Custom room scans, photographs, derived scene assets, project policy checkpoints, and recorded rollouts are not included. Reproducing the original simulation requires those separately supplied inputs as well as Isaac Sim; cloning this repository alone is not a complete runnable demo.

## What the demonstration shows

The original task uses a frozen grasping/walking policy and an explicit floor disturbance. The paired recovery comparison starts from the same observable state near 49 seconds and runs for eight seconds. Its baseline uses a balance-only controller; its protective branch uses a selected hybrid controller/policy checkpoint.

The recovery reset does not restore the full PhysX solver/contact cache. The shared approach and recovery branches in the film are joined during editing, rather than one continuous online rollout. A selected successful demonstration is not a held-out benchmark or a claim of general real-world safety. See [native simulation details](simulation/README.md) for the exact modes.

## Start here: inspect and validate the source

Python 3.10 or later is enough for these checks; they do not install packages, start Isaac Sim, or train a policy:

```bash
python3 scripts/verify.py --source-only
python3 -m unittest discover -s tests -v
python3 scripts/reproduce.py --dry-run --output outputs/preview-plan
```

The source check verifies the archived research code against its saved SHA256 manifests. The tests check launch arguments, checkpoint handling, and the handling of newly generated evidence. They do not validate physics or policy performance.

## Code map

| Location | Purpose |
| --- | --- |
| `training/train.py` | Explicit finite-budget RSI/PPO training and strict checkpoint resume |
| `training/evaluate.py` | Independent policy evaluation |
| `training/new_experiment.py` | Create an editable experiment while preserving the frozen source |
| `simulation/native.py` | Original task, baseline, protective policy, and intro simulation launchers |
| `simulation/archive/saferobot/` | Pinned task/control/training source and required configuration snapshots |
| `presentation/` | Film composition from newly recorded simulation outputs |
| `scripts/` | Dependency fetching, environment setup, data import, verification, and reproduction |
| `configs/`, `manifests/` | Dependency versions, asset URLs, checksums, and provenance |
| `tests/` | CPU-only launcher and media-evidence tests |

The main recovery implementation is under:

```text
simulation/archive/saferobot/training/releases/
  20261117_human_protection_rsi_pilot_v2/saferobot/training/safety_recovery/
```

Read `env.py` for observations, actions, rewards, and outcome measurements; `env_rsi.py`, `rsi_runtime.py`, and `curriculum.py` for recovery-state admission and sampling; and `train.py` for PPO and checkpoint semantics. Configuration and source snapshots inside historical `logs/` and `runs/` paths are retained because the checkpoint verification depends on their content. Runtime logs, caches, checkpoints, and media files are excluded.

## Dependencies and unavailable inputs

The recorded environment used Ubuntu 22.04, Isaac Sim 5.1, IsaacLab v2.3.2, WBC-AGILE v1.2, and an NVIDIA RTX 4080 with 16 GB memory. Native simulation requires a supported NVIDIA GPU; the original high-definition entry checks for about 14 GB of free GPU memory. Run Kit processes sequentially.

- Install the licensed Isaac Sim 5.1 binary distribution separately.
- The exact IsaacLab/WBC-AGILE commits and public asset URLs are in `manifests/downloads.json`; `scripts/fetch_assets.py` downloads and verifies them.
- The training overlay dependencies are in `configs/isaac_overlay_requirements.txt`. PyTorch, torchvision, Warp, and TensorDict are handled by `scripts/setup_isaac_env.sh`, not a generic environment-wide pip install.
- Film composition uses `configs/render_requirements.txt`, FFmpeg/FFprobe, and system fonts. The setup entry is `scripts/setup_film.sh`.
- Custom scenes, room imagery, project checkpoints, and historical input traces are enumerated by `manifests/local_data.json` and `configs/render_assets.json`. **There is no public data download in this release.** Contact the project author through the website if you need to discuss access. Do not substitute arbitrary files for hash-verified inputs.

The archive retains historical `/home/ly/...` strings to preserve source and checkpoint hashes. The launchers map your checkout and `ISAAC_SIM_ROOT` into those logical paths using Linux `bubblewrap`; you do not need that username or filesystem layout. The mapping is a compatibility mechanism, not a security sandbox. Read [environment setup](docs/SETUP_ISAAC.md) before running it.

## Run with authorized project inputs

Only follow this section after obtaining a compatible project-data bundle. The bundle is not downloaded by the commands below.

```bash
# Import the separately supplied bundle, then verify all required local inputs.
python3 scripts/import_data.py /absolute/path/to/SAFE-RSI-local-data.tar.gz
python3 scripts/verify.py --local

# Install Linux system dependencies as appropriate for your machine:
# git, bubblewrap, ffmpeg, fonts-dejavu-core, fonts-liberation2, python3-venv
export ISAAC_SIM_ROOT=/absolute/path/to/isaac-sim
python3 scripts/fetch_assets.py --fetch
bash scripts/setup_isaac_env.sh
python3 scripts/fetch_assets.py --check

# Use fresh output directories; run one simulation at a time.
python3 simulation/native.py baseline --output outputs/native-baseline
python3 simulation/native.py rsi --output outputs/native-rsi
```

For training, the default budget is 2,048 environments × 12 updates × 64 steps per environment. Inspect the exact command before starting:

```bash
python3 training/train.py --mode iterative --output outputs/rsi-01 --dry-run
python3 training/train.py --mode iterative --output outputs/rsi-01
python3 training/train.py --mode off --output outputs/ppo-01
```

A dry run still requires the selected parent checkpoint, because it validates that input before constructing the launch command. `--resume` is strict: changes to task inputs, source, environment count, seed, or other recorded settings can reject a checkpoint. New training is not guaranteed to reproduce the selected film outcome. See [training and development notes](docs/TRAINING_DEVELOPMENT.md) and [architecture](docs/ARCHITECTURE.md) for details; these historical technical notes are in Chinese.

## Publication scope and licensing

This public repository is a clean source snapshot; it contains no history from the private development repository. No repository-wide license has been chosen for the author's research code. Public availability does not itself grant a redistribution license. Third-party software and assets retain their upstream terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the retained [asset audit](docs/EXTERNAL_ASSETS_AUDIT.json).

Source verification and CPU-only tests were run for this release. Full Isaac simulation, training, and film generation were not rerun as part of code packaging.
