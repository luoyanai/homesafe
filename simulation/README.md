# Native simulation sources

These commands run physics and frozen policy inference. They never start training.

```bash
export ISAAC_SIM_ROOT=/path/to/isaac-sim
python3 simulation/native.py intro --output outputs/intro
python3 simulation/native.py original --output outputs/original
python3 simulation/native.py baseline --output outputs/baseline
python3 simulation/native.py rsi --output outputs/rsi
```

Use a fresh output directory for each command. Recordings and the effective launch command are written below it. `--print-command` prints the full command without starting Isaac. `intro` records to `capture/`; the other modes also record to `capture/`.

The launcher uses Linux `bubblewrap` (`sudo apt install bubblewrap`) to map `simulation/archive/saferobot` to its original `/home/ly/saferobot` path and your Isaac installation to `/home/ly/Isaac/isaac-sim`. This preserves the archived source, checkpoint and snapshot hash checks without editing scientific inputs. The original byte-identical sources are listed in `source_manifest.json`. `required_assets.json` lists the additional verified inputs. The home directory and `/tmp` are writable for Isaac user caches; this namespace is a path compatibility mechanism, not a security sandbox.

The independent intro changes only its output directory constant in memory. Its code and asset hashes remain the original ones. No physics or rendering parameter is overridden by the wrapper. For original/baseline/RSI, only the output command argument is changed. The original full-task command and seed are retained in `original_launch.json`.

The recorded platform was Ubuntu 22.04.5, NVIDIA RTX 4080 (16 GB), driver 580.173.02, Isaac Sim `5.1.0-rc.19+release.26219.9c81211b.gl`. The A/C entry requires at least 14000 MiB free and an exclusive GPU compute slot, although its physics solver is CPU. RTX rendering still requires the GPU. See the root dependency instructions for IsaacLab and WBC-AGILE.

- `intro`: independent 16-second bottle/chair physics demonstration. No robot, human, policy or optimizer. It is not a continuous precursor to the original task. The chair axle damping is the disclosed intro-only 0.006 Nms/rad.
- `original`: frozen original learned policy grasps/carries and walks; a disclosed floor perturbation causes contact/fall. A single native attempt, not pose replay. It is not the matched A baseline.
- `baseline`: eight-second `balance_only` controller ablation at observable 49-second cold initialization. Its learned actor is not called.
- `rsi`: eight-second deterministic inference with the selected 12-update hybrid protective checkpoint. Evaluation-time RSI sampling is disabled. The observable state reset is not a full PhysX solver checkpoint, and the original full-task prefix is not continued live into A/C.

The released film reuses already recorded native frames, edits playback speed, and adds editorial bridges/value/memory graphics. Running these four commands produces new native recordings rather than replaying recorded robot trajectories. Recreating the complete edited film is a separate presentation step. Exact video pixels and outcomes across different Isaac/driver versions are not claimed.

Some `train.py` and test source files remain because the checkpoint verifier hashes its entire recorded source map before evaluation. Their presence does not run them. The SHA manifest identifies these as mandatory checkpoint hash dependencies.
