#!/usr/bin/env python3
"""Train the dual-bottle task with AGILE v1.2's real RSL-RL PPO runner.

Run with training/run_python.sh. --max_iterations is the number of PPO
updates in this invocation, including when continuing a checkpoint.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

TRAINING_DIR = Path(__file__).resolve().parent


def configure_local_logging() -> None:
    # The runner is explicitly set to TensorBoard below. These also stop an
    # imported optional library from activating network experiment logging.
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_actor_only_warm_start(runner, checkpoint: Path, init_noise_std: float) -> dict:
    """Transfer a compatible actor/input normalizer into a fresh PPO runner.

    Deliberately never calls runner.load: that restores critic/reward statistics.
    The caller first validates task, full observation/action schema and assets.
    """
    import math
    import torch
    if runner.current_learning_iteration != 0 or runner.alg.optimizer.state:
        raise ValueError("Actor-only warm start requires a fresh runner and optimizer")
    if not math.isfinite(init_noise_std) or init_noise_std <= 0.:
        raise ValueError("Actor-only exploration standard deviation must be finite and positive")
    policy = runner.alg.policy
    noise_type = getattr(policy, "noise_std_type", None)
    if noise_type not in ("scalar", "log"):
        raise ValueError("Actor-only transfer requires separate scalar/log exploration parameters")
    loaded = torch.load(checkpoint, map_location=runner.device, weights_only=False)
    actor = {key[len("actor."):]: value for key, value in loaded["model_state_dict"].items()
             if key.startswith("actor.")}
    def compatible(target, source, label):
        if set(target) != set(source) or any(
                target[k].shape != source[k].shape or target[k].dtype != source[k].dtype
                or not torch.isfinite(source[k]).all() for k in target):
            raise ValueError(f"Actor-only {label} tensor schema mismatch; no padding or partial load permitted")
    compatible(policy.actor.state_dict(), actor, "actor")
    parent_normalized = "obs_norm_state_dict" in loaded
    if bool(runner.empirical_normalization) != parent_normalized:
        raise ValueError("Actor-only observation normalization mode changed")
    if runner.empirical_normalization:
        compatible(runner.obs_normalizer.state_dict(), loaded["obs_norm_state_dict"], "observation normalizer")
    # Validate every transferred tensor before mutating this fresh runner.
    policy.actor.load_state_dict(actor, strict=True)
    if runner.empirical_normalization:
        runner.obs_normalizer.load_state_dict(loaded["obs_norm_state_dict"], strict=True)
    with torch.no_grad():
        noise = policy.std if noise_type == "scalar" else policy.log_std
        noise.fill_(init_noise_std if noise_type == "scalar" else math.log(init_noise_std))
    runner.current_learning_iteration = 0
    return {"mode": "same_task_actor_only_warmstart", "parent_checkpoint": str(checkpoint),
        "parent_checkpoint_sha256": sha256(checkpoint), "parent_iteration": loaded.get("iter"),
        "transferred": ["actor_parameters", "actor_observation_normalizer"] if runner.empirical_normalization else ["actor_parameters"],
        "fresh": ["critic_parameters", "privileged_observation_normalizer", "reward_value_normalization", "ppo_optimizer", "iteration_counter"],
        "optimizer_loaded": False, "critic_loaded": False, "reward_normalizer_loaded": False,
        "exploration_std_reset": {"value": init_noise_std, "noise_std_type": noise_type, "source": "new_policy_config"},
        "initial_iteration": 0, "actor_tensor_count": len(actor),
        "critic_observation_stream": ("shared_actor_normalized_observations" if runner.privileged_obs_type is None
                                      else "fresh_privileged_observation_normalizer"),
        "normalizer_note": "With no separate critic observation group, RSL feeds actor-normalized observations to the fresh critic; input normalization is not value/reward normalization."}


def validate_room_geometry_migration(saved, current, parent_report, task, actor_only, audit_path):
    """Authorize only audited room assets for an otherwise compatible143/12 actor."""
    from play_task import canonical_config_json
    if (not actor_only or parent_report.get("task") != task
            or parent_report.get("task_family") != "right_loaded_walk"
            or (parent_report.get("observation_dimension"), parent_report.get("action_dimension")) != (143, 12)
            or current.get("right_policy_observation_dim") != 143 or current.get("right_policy_action_dim") != 12
            or saved.get("skill_name") != current.get("skill_name")):
        raise ValueError("Room geometry migration requires same-task143/12 loaded-walk actor-only warm start")
    for field in ("actions", "observations", "right_observation_layout", "rsi_reference_sha256",
                  "loaded_walk_upper_source", "frozen_upper_checkpoint_sha256"):
        if canonical_config_json(saved.get(field)) != canonical_config_json(current.get(field)):
            raise ValueError(f"Room geometry migration changed protected field: {field}")
    if canonical_config_json(saved["scene"]["robot"]) != canonical_config_json(current["scene"]["robot"]):
        raise ValueError("Room geometry migration changed protected robot settings")
    names = {"office_training_plane.usdc", "office_content_plane.usdc"}
    def room_hashes(cfg):
        values = cfg.get("rsi_room_asset_sha256", {})
        result = {Path(path).name: digest for path, digest in values.items()}
        if len(values) != 2 or set(result) != names:
            raise ValueError("Room geometry migration permits exactly the two office USD assets")
        return result
    old_hashes, new_hashes = room_hashes(saved), room_hashes(current)
    if old_hashes == new_hashes:
        raise ValueError("Room geometry migration requested without a room asset change")
    entry = Path(current["rsi_room_asset_path"]).resolve(strict=True)
    if entry.name != "office_training_plane.usdc":
        raise ValueError("Room geometry migration requires the office wrapper basename")
    for path, digest in current["rsi_room_asset_sha256"].items():
        asset = Path(path).resolve(strict=True)
        if asset.parent != entry.parent or sha256(asset) != digest:
            raise ValueError("New room asset location/SHA differs from the current config")
    if Path(current["scene"]["office"]["spawn"]["usd_path"]).resolve(strict=True) != entry:
        raise ValueError("New scene office path differs from its declared room wrapper")
    audit_path = Path(audit_path).expanduser().resolve(strict=True)
    audit = json.loads(audit_path.read_text())
    if audit.get("schema") != "saferobot_room_geometry_change_v1" or audit.get("passed") is not True:
        raise ValueError("Room geometry audit must use the supported schema and pass")
    required = {"table_unchanged", "bottles_unchanged", "robot_start_unchanged", "physics_limits_unchanged"}
    invariants = audit.get("invariant_checks", {})
    if (not isinstance(invariants, dict) or not required.issubset(invariants)
            or any(value is not True for value in invariants.values())):
        raise ValueError("Room geometry audit must pass every required invariant")
    change = audit.get("change", {})
    # These are the two explicit user-authorized migrations, not a generic
    # permission to replace room geometry. Later expansion requires its lineage.
    initial_expansion = (change.get("aisle_width_delta_m") == .15
                         and change.get("corridor_center_shift_m") == .075
                         and change.get("prior_expansion_m", 0.) == 0.
                         and change.get("total_expansion_m", .15) == .15)
    additional_expansion = (change.get("aisle_width_delta_m") == .30
                            and change.get("corridor_center_shift_m") == .15
                            and change.get("prior_expansion_m") == .15
                            and change.get("total_expansion_m") == .45)
    if not (initial_expansion or additional_expansion):
        raise ValueError("Room geometry audit must describe the authorized initial15cm or additional30cm (total45cm, prior15cm) expansion")
    for field, expected in (("source_assets", old_hashes), ("derived_assets", new_hashes)):
        assets = audit.get(field, {})
        if (not isinstance(assets, dict) or set(assets) != names
                or any(not isinstance(assets[name], dict) or assets[name].get("sha256") != expected[name]
                       or Path(assets[name].get("path", "")).name != name for name in names)):
            raise ValueError(f"Room geometry audit {field} does not match the checkpoint/config hashes")
    return {"mode": "explicit_audited_room_geometry_actor_only_warmstart",
            "audit_path": str(audit_path), "audit_sha256": sha256(audit_path),
            "old_room_sha256": old_hashes, "new_room_sha256": new_hashes,
            "old_room_path": saved["rsi_room_asset_path"], "new_room_path": str(entry),
            "change": change, "invariant_checks": invariants,
            "strict_resume": False, "actor_only": True,
            "protected": ["task143/12", "robot", "actions", "observations", "reset_reference", "frozen_upper_teacher"]}


def capture_migrated_room_inputs(env_cfg, snapshot: Path, migration):
    """Capture the exact versioned cfg assets and audit before path relocation."""
    manifest = json.loads((snapshot / "manifest.json").read_text())
    files = []
    for path, expected in env_cfg.rsi_room_asset_sha256.items():
        source = Path(path).resolve(strict=True)
        if sha256(source) != expected:
            raise ValueError("Room asset changed before migration snapshot")
        target = snapshot / "inputs/office_assets" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha256(target) != expected:
            raise ValueError("Room asset changed while copying migration snapshot")
        files.append({"original_path": str(source), "snapshot_path": str(target.relative_to(snapshot)), "sha256": expected})
    audit = Path(migration["audit_path"])
    target = snapshot / "inputs/room_geometry_audit.json"
    shutil.copy2(audit, target)
    if sha256(target) != migration["audit_sha256"]:
        raise ValueError("Room geometry audit changed while copying migration snapshot")
    manifest["office_assets"] = {"entry": "inputs/office_assets/office_training_plane.usdc", "files": files}
    manifest["room_geometry_migration"] = {**migration, "audit_snapshot_path": str(target.relative_to(snapshot))}
    write_report(snapshot / "manifest.json", manifest)


def capture_sources(destination: Path, physical_pick_bc_report: Path | None = None) -> None:
    """Copy the project code and seed input before importing task modules."""
    destination.mkdir(parents=True, exist_ok=True)
    for package in ("dual_bottle", "single_bottle", "manipulation", "motion_reference"):
        for source in sorted((TRAINING_DIR / package).rglob("*.py")):
            data = source.read_bytes()
            compile(data, str(source), "exec")
            target = destination / source.relative_to(TRAINING_DIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    for name in ("train_task.py", "play_task.py", "pretrain_bc.py", "policy_vec_wrapper.py", "native_training_view.py"):
        shutil.copy2(TRAINING_DIR / name, destination / name)
    seed_environment = {key: os.environ.get(key) for key in ("SAFEROBOT_GRASP_SEED", "SAFEROBOT_GRASP_SEED_PHASE", "SAFEROBOT_GRASP_CLOSURE_INIT", "SAFEROBOT_G1_USD", "SAFEROBOT_OFFICE_FLOOR", "SAFEROBOT_RSI_REFERENCE", "SAFEROBOT_RSI_ROOM", "SAFEROBOT_MOTION_REFERENCE", "SAFEROBOT_FAST_HANDOFF_BANK")}
    manifest = {"files": {str(path.relative_to(destination)): sha256(path) for path in sorted(destination.rglob("*.py"))},
                "environment": seed_environment, "grasp_seed": None, "rsi_reference": None}
    if seed_environment["SAFEROBOT_GRASP_SEED"]:
        source = Path(seed_environment["SAFEROBOT_GRASP_SEED"]).expanduser().resolve(strict=True)
        target = destination / "inputs" / "grasp_seed.json"
        target.parent.mkdir()
        shutil.copy2(source, target)
        manifest["grasp_seed"] = {"original_path": str(source), "snapshot_path": "inputs/grasp_seed.json",
                                  "sha256": sha256(target), "selected_phase": seed_environment["SAFEROBOT_GRASP_SEED_PHASE"] or "pregrasp"}
    if seed_environment["SAFEROBOT_RSI_REFERENCE"]:
        source = Path(seed_environment["SAFEROBOT_RSI_REFERENCE"]).expanduser().resolve(strict=True)
        target = destination / "inputs" / "rsi_reference_states.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest["rsi_reference"] = {"original_path": str(source), "snapshot_path": "inputs/rsi_reference_states.json",
                                     "sha256": sha256(target)}
    if seed_environment["SAFEROBOT_FAST_HANDOFF_BANK"]:
        from dual_bottle.fast_reset_bank import load_handoff_bank
        source = Path(seed_environment["SAFEROBOT_FAST_HANDOFF_BANK"]).expanduser().resolve(strict=True)
        data, _digest = load_handoff_bank(source)
        target = destination / "inputs" / "fast_handoff" / "compact_handoff_bank.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        provenance = target.parent / "provenance"
        provenance.mkdir()
        original_provenance = source.parent / "provenance"
        probe_report = original_provenance / "probe_report.json"
        if probe_report.is_file():
            probe_source = original_provenance / "source"
            probe_env = original_provenance / "env.yaml"
        else:
            probe_report = Path(data["source_probe_report"]).resolve(strict=True)
            probe_metadata = json.loads(probe_report.read_text())
            probe_source = Path(probe_metadata["source_snapshot"]).resolve(strict=True)
            probe_env = probe_report.parent / "env.yaml"
        shutil.copy2(probe_report, provenance / "probe_report.json")
        shutil.copy2(probe_env, provenance / "env.yaml")
        shutil.copytree(probe_source, provenance / "source", ignore=shutil.ignore_patterns("__pycache__"))
        manifest["fast_handoff_bank"] = {"original_path": str(source), "snapshot_path": str(target.relative_to(destination)), "sha256": sha256(target),
            "files": [{"snapshot_path": str(path.relative_to(destination)), "sha256": sha256(path)}
                      for path in sorted(target.parent.rglob("*")) if path.is_file()]}
    if seed_environment["SAFEROBOT_MOTION_REFERENCE"]:
        source = Path(seed_environment["SAFEROBOT_MOTION_REFERENCE"]).expanduser().resolve(strict=True)
        provenance = source.with_suffix(".manifest.json")
        if not provenance.is_file():
            raise FileNotFoundError(f"Motion reference provenance is required: {provenance}")
        files = []
        for original in (source, provenance):
            target = destination / "inputs" / "motion" / original.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
            files.append({"original_path": str(original), "snapshot_path": str(target.relative_to(destination)), "sha256": sha256(target)})
        generation = json.loads(provenance.read_text()).get("generation", {})
        for item in generation.get("raw_input_files", []) + generation.get("raw_output_files", []):
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("raw",):
                raise ValueError("Motion generation evidence must use paths below the clip's raw/ directory.")
            original = (source.parent / relative).resolve(strict=True)
            if not original.is_relative_to(source.parent) or sha256(original) != item["sha256"]:
                raise ValueError(f"Motion generation evidence path/SHA mismatch: {relative}")
            target = destination / "inputs" / "motion" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
            entry = {"original_path": str(original), "snapshot_path": str(target.relative_to(destination)), "sha256": sha256(target)}
            if entry not in files:
                files.append(entry)
        manifest["motion_reference"] = {"snapshot_path": files[0]["snapshot_path"], "sha256": files[0]["sha256"], "files": files}
    if seed_environment["SAFEROBOT_RSI_ROOM"]:
        entry = Path(seed_environment["SAFEROBOT_RSI_ROOM"]).expanduser().resolve(strict=True)
        if entry.name != "office_training_plane.usdc":
            raise ValueError("RSI office snapshot supports the verified office_training_plane.usdc wrapper only.")
        manifest["office_assets"] = {"entry": "inputs/office_assets/" + entry.name, "files": []}
        for source in (entry, entry.with_name("office_content_plane.usdc")):
            target = destination / "inputs" / "office_assets" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            manifest["office_assets"]["files"].append({"original_path": str(source),
                "snapshot_path": str(target.relative_to(destination)), "sha256": sha256(target)})
    if physical_pick_bc_report is not None:
        # Validate the original physical evidence before deriving path-only
        # relocation. Every copied payload remains byte-for-byte identical.
        from pretrain_bc import validate_demonstration
        evidence = validate_demonstration(physical_pick_bc_report)
        folder = destination / "inputs" / "physical_pick_bc"
        folder.mkdir(parents=True)
        original = evidence["report_path"]
        shutil.copy2(original, folder / "original_report.json")
        derived = dict(evidence["report"])
        for key, source, relative in (
            ("trace_file", evidence["paths"]["trace"], "trace.npz"),
            ("env_config_file", evidence["paths"]["env"], "env.yaml"),
            ("agent_config_file", evidence["paths"]["agent"], "agent.yaml"),
            ("rollout_plan_file", Path(evidence["scope_checks"]["rollout_plan"]), "rollout_plan.json")):
            shutil.copy2(source, folder / relative)
            derived[key] = relative
        shutil.copytree(evidence["paths"]["source"], folder / "source", ignore=shutil.ignore_patterns("__pycache__"))
        derived["source_snapshot"] = "source"
        seed_path = Path(evidence["report"]["seed_snapshot_file"])
        seed_relative = seed_path.relative_to(evidence["paths"]["source"])
        derived["seed_snapshot_file"] = str(Path("source") / seed_relative)
        write_report(folder / "report.json", derived)
        manifest["physical_pick_bc"] = {"original_report": str(original), "original_report_sha256": sha256(original),
            "report_snapshot_path": str((folder / "report.json").relative_to(destination)),
            "role": "Validated real-contact grasp/lift supervision only; no compact-arm/full-delivery demonstration claim.",
            "relocation": "Only path fields in report.json relocated; original_report.json and all physical payload bytes preserved.",
            "files": [{"snapshot_path": str(path.relative_to(destination)), "sha256": sha256(path)}
                      for path in sorted(folder.rglob("*")) if path.is_file()]}
    write_report(destination / "manifest.json", manifest)


def check_sources_unchanged(snapshot: Path) -> None:
    """Reject a run if concurrent edits changed code while it was imported."""
    manifest = json.loads((snapshot / "manifest.json").read_text())
    changed = [name for name, digest in manifest["files"].items() if sha256(TRAINING_DIR / name) != digest]
    seed = manifest["grasp_seed"]
    if seed and sha256(Path(seed["original_path"])) != seed["sha256"]:
        changed.append(seed["original_path"])
    reference = manifest.get("rsi_reference")
    if reference and sha256(Path(reference["original_path"])) != reference["sha256"]:
        changed.append(reference["original_path"])
    handoff = manifest.get("fast_handoff_bank")
    if handoff and sha256(Path(handoff["original_path"])) != handoff["sha256"]:
        changed.append(handoff["original_path"])
    for asset in manifest.get("office_assets", {}).get("files", []):
        if sha256(Path(asset["original_path"])) != asset["sha256"]:
            changed.append(asset["original_path"])
    for item in manifest.get("motion_reference", {}).get("files", []):
        if sha256(Path(item["original_path"])) != item["sha256"]:
            changed.append(item["original_path"])
    for item in manifest.get("frozen_upper_policy", {}).get("files", []):
        if sha256(Path(item["original_path"])) != item["sha256"]:
            changed.append(item["original_path"])
    migration = manifest.get("room_geometry_migration")
    if migration and sha256(Path(migration["audit_path"])) != migration["audit_sha256"]:
        changed.append(migration["audit_path"])
    if changed:
        raise RuntimeError(f"Project sources changed during initialization; relaunch for a reproducible checkpoint: {changed}")


def check_frozen_sources(snapshot: Path) -> None:
    manifest = json.loads((snapshot / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if sha256(snapshot / name) != expected:
            raise RuntimeError(f"Frozen checkpoint source changed during initialization: {snapshot / name}")
    for name in ("grasp_seed", "validation_seed", "rsi_reference", "fast_handoff_bank"):
        seed = manifest.get(name)
        if seed and sha256(snapshot / seed["snapshot_path"]) != seed["sha256"]:
            raise RuntimeError(f"Frozen checkpoint {name} input changed.")
    for asset in manifest.get("office_assets", {}).get("files", []):
        if sha256(snapshot / asset["snapshot_path"]) != asset["sha256"]:
            raise RuntimeError(f"Frozen checkpoint office asset changed: {asset['snapshot_path']}")
    migration = manifest.get("room_geometry_migration")
    if migration and sha256(snapshot / migration["audit_snapshot_path"]) != migration["audit_sha256"]:
        raise RuntimeError("Frozen room geometry audit changed")
    for item in manifest.get("motion_reference", {}).get("files", []):
        if sha256(snapshot / item["snapshot_path"]) != item["sha256"]:
            raise RuntimeError(f"Frozen motion reference changed: {item['snapshot_path']}")
    for item in manifest.get("physical_pick_bc", {}).get("files", []):
        if sha256(snapshot / item["snapshot_path"]) != item["sha256"]:
            raise RuntimeError(f"Frozen physical supervision evidence changed: {item['snapshot_path']}")
    for item in manifest.get("fast_handoff_bank", {}).get("files", []):
        if sha256(snapshot / item["snapshot_path"]) != item["sha256"]:
            raise RuntimeError(f"Frozen compact handoff evidence changed: {item['snapshot_path']}")
    for item in manifest.get("frozen_upper_policy", {}).get("files", []):
        if sha256(snapshot / item["snapshot_path"]) != item["sha256"]:
            raise RuntimeError(f"Frozen upper policy evidence changed: {item['snapshot_path']}")


def capture_frozen_upper_input(env_cfg, snapshot: Path) -> None:
    """Archive the fixed upper actor and its verified original run provenance."""
    from policy_vec_wrapper import is_loaded_walk_config
    if not is_loaded_walk_config(env_cfg) or env_cfg.loaded_walk_upper_source == "analytic_zero_ablation":
        return
    if env_cfg.loaded_walk_upper_source != "frozen_pick_policy":
        raise ValueError("Unsupported loaded-walk upper policy source")
    checkpoint = Path(env_cfg.frozen_upper_checkpoint).expanduser().resolve(strict=True)
    expected = env_cfg.frozen_upper_checkpoint_sha256
    if not expected or sha256(checkpoint) != expected:
        raise ValueError("Frozen upper checkpoint differs from the explicitly pinned SHA256")
    run = checkpoint.parent
    check_frozen_sources(run / "source")
    target = snapshot / "inputs" / "frozen_upper"
    target.mkdir(parents=True, exist_ok=False)
    shutil.copy2(checkpoint, target / checkpoint.name)
    shutil.copy2(run / "run_report.json", target / "run_report.json")
    for name in ("env.yaml", "agent.yaml"):
        (target / "params").mkdir(exist_ok=True)
        shutil.copy2(run / "params" / name, target / "params" / name)
    shutil.copytree(run / "source", target / "source", ignore=shutil.ignore_patterns("__pycache__"))
    files = []
    for path in sorted(target.rglob("*")):
        if path.is_file():
            original = run / path.relative_to(target)
            digest = sha256(path)
            if sha256(original) != digest:
                raise ValueError(f"Frozen upper input changed while copying: {original}")
            files.append({"original_path": str(original), "snapshot_path": str(path.relative_to(snapshot)),
                          "sha256": digest})
    manifest = json.loads((snapshot / "manifest.json").read_text())
    manifest["frozen_upper_policy"] = {"original_path": str(checkpoint),
        "snapshot_path": str((target / checkpoint.name).relative_to(snapshot)),
        "sha256": expected, "source": "frozen_pick_policy", "files": files}
    write_report(snapshot / "manifest.json", manifest)


def redirect_frozen_inputs(env_cfg, snapshot: Path) -> dict:
    """Keep RSI reset data on the verified immutable snapshot, not a mutable path."""
    manifest = json.loads((snapshot / "manifest.json").read_text())
    reference = manifest.get("rsi_reference")
    overrides = {}
    upper = manifest.get("frozen_upper_policy")
    if getattr(env_cfg, "loaded_walk_upper_source", None) == "frozen_pick_policy":
        if not upper or upper.get("sha256") != env_cfg.frozen_upper_checkpoint_sha256:
            raise ValueError("Loaded walking requires the exact frozen upper policy input manifest")
        for item in upper["files"]:
            if sha256(snapshot / item["snapshot_path"]) != item["sha256"]:
                raise ValueError("Frozen upper policy input SHA mismatch")
        path = str((snapshot / upper["snapshot_path"]).resolve(strict=True))
        if sha256(Path(path)) != upper["sha256"]:
            raise ValueError("Frozen upper checkpoint SHA mismatch")
        overrides["frozen_upper_checkpoint"] = {"before": env_cfg.frozen_upper_checkpoint, "after": path,
                                                "sha256": upper["sha256"]}
        env_cfg.frozen_upper_checkpoint = path
    handoff = manifest.get("fast_handoff_bank")
    if handoff:
        path = snapshot / handoff["snapshot_path"]
        if sha256(path) != handoff["sha256"]:
            raise ValueError("Frozen compact handoff bank SHA mismatch")
        os.environ["SAFEROBOT_FAST_HANDOFF_BANK"] = str(path)
        if getattr(env_cfg, "fast_handoff_bank_sha256", None) != handoff["sha256"]:
            raise ValueError("Environment compact bank differs from its frozen input")
        overrides["fast_handoff_bank_path"] = {"before": env_cfg.fast_handoff_bank_path, "after": str(path)}
        env_cfg.fast_handoff_bank_path = str(path)
    motion = manifest.get("motion_reference")
    if motion:
        for item in motion["files"]:
            if sha256(snapshot / item["snapshot_path"]) != item["sha256"]:
                raise ValueError("Frozen motion reference/provenance SHA mismatch.")
        path = str((snapshot / motion["snapshot_path"]).resolve(strict=True))
        os.environ["SAFEROBOT_MOTION_REFERENCE"] = path
        if getattr(env_cfg, "motion_reference_sha256", None) != motion["sha256"]:
            raise ValueError("Tracking config SHA differs from the frozen motion reference.")
        overrides["motion_reference_path"] = {"before": env_cfg.motion_reference_path, "after": path}
        env_cfg.motion_reference_path = path
        provenance = str(Path(path).with_suffix(".manifest.json"))
        if hasattr(env_cfg, "motion_manifest_path"):
            if sha256(Path(provenance)) != env_cfg.motion_manifest_sha256:
                raise ValueError("Tracking config provenance SHA differs from its frozen manifest.")
            overrides["motion_manifest_path"] = {"before": env_cfg.motion_manifest_path, "after": provenance}
            env_cfg.motion_manifest_path = provenance
    if reference:
        path = (snapshot / reference["snapshot_path"]).resolve(strict=True)
        if sha256(path) != reference["sha256"]:
            raise ValueError("Frozen RSI reference SHA mismatch.")
        os.environ["SAFEROBOT_RSI_REFERENCE"] = str(path)
        if hasattr(env_cfg, "rsi_reference_path"):
            if env_cfg.rsi_reference_sha256 != reference["sha256"]:
                raise ValueError("RSI config SHA differs from its immutable reference input.")
            overrides["rsi_reference_path"] = {"before": env_cfg.rsi_reference_path, "after": str(path),
                                               "sha256": reference["sha256"]}
            env_cfg.rsi_reference_path = str(path)
    office = manifest.get("office_assets")
    if office:
        files = {str((snapshot / item["snapshot_path"]).resolve(strict=True)): item["sha256"] for item in office["files"]}
        if any(sha256(Path(path)) != digest for path, digest in files.items()):
            raise ValueError("Frozen office asset SHA mismatch.")
        entry = str((snapshot / office["entry"]).resolve(strict=True))
        os.environ["SAFEROBOT_RSI_ROOM"] = entry
        if hasattr(env_cfg, "rsi_room_asset_path"):
            old_hashes = env_cfg.rsi_room_asset_sha256
            if {Path(path).name: digest for path, digest in old_hashes.items()} != {Path(path).name: digest for path, digest in files.items()}:
                raise ValueError("RSI room config SHA differs from its immutable office assets.")
            for name, value in (("rsi_room_asset_path", entry), ("rsi_room_asset_sha256", files)):
                overrides[name] = {"before": getattr(env_cfg, name), "after": value}
                setattr(env_cfg, name, value)
            office_cfg = getattr(env_cfg.scene, "office", None)
            if office_cfg is not None:
                previous = office_cfg.spawn.usd_path
                if Path(previous).name != Path(entry).name:
                    raise ValueError("Stage office scene does not refer to its verified RSI room wrapper.")
                overrides["scene.office.spawn.usd_path"] = {"before": previous, "after": entry}
                office_cfg.spawn.usd_path = entry
    return overrides


def apply_config_path_overrides(saved: dict, overrides: dict) -> None:
    """Apply audited dotted paths to the expected saved config for comparison."""
    for path, change in overrides.items():
        cursor = saved
        parts = path.split(".")
        for part in parts[:-1]:
            cursor = cursor[part]
        cursor[parts[-1]] = change["after"]


def configuration_diff(before, after, path="") -> list[dict]:
    """Describe every changed leaf in JSON-canonical configuration dictionaries."""
    if isinstance(before, dict) and isinstance(after, dict):
        changes = []
        for key in sorted(set(before) | set(after)):
            child = f"{path}.{key}" if path else key
            if key not in before or key not in after:
                changes.append({"path": child, "before_present": key in before, "after_present": key in after,
                                "before": before.get(key), "after": after.get(key)})
            else:
                changes.extend(configuration_diff(before[key], after[key], child))
        return changes
    return [] if before == after else [{"path": path, "before": before, "after": after}]


def derive_stage_cfg(env_cfg, stage: int, parent_source: Path) -> dict:
    """Change curriculum only through the verified checkpoint's frozen class."""
    from play_task import canonical_config_json
    module = sys.modules[type(env_cfg).__module__]
    if not Path(module.__file__).resolve().is_relative_to(parent_source.resolve()):
        raise ValueError("Derived curriculum class must come from the parent checkpoint's frozen source.")
    before = json.loads(canonical_config_json(env_cfg.to_dict()))
    if not callable(getattr(env_cfg, "set_stage", None)):
        raise ValueError("Frozen checkpoint configuration has no set_stage method.")
    env_cfg.set_stage(stage)
    after = json.loads(canonical_config_json(env_cfg.to_dict()))
    for name in ("actions", "observations", "upper_init_seed"):
        if before[name] != after[name]:
            raise ValueError(f"Derived stage changed checkpoint {name}; a new policy task is required.")
    for name in ("rsi_reference_sha256", "rsi_room_asset_sha256", "motion_reference_sha256"):
        if before.get(name) != after.get(name):
            raise ValueError(f"Derived stage changed frozen input {name}.")
    return {"mode": "derived_stage", "parent_stage": before["stage"], "stage": stage,
            "frozen_config_class": type(env_cfg).__module__ + ":" + type(env_cfg).__qualname__,
            "frozen_config_source": str(Path(module.__file__).resolve()),
            "overrides": configuration_diff(before, after),
            "preserved": ["actor_and_critic_parameters", "observation_normalizer", "actions", "observations", "upper_init_seed", "frozen_reference_and_room_inputs"],
            "meaning": "Explicit curriculum/reset/scene derivation; parent weights preserved, not a strict unchanged-MDP resume."}


def override_lower_command_std(runner, env, values) -> dict | None:
    """Explicitly change only vx/vy/yaw exploration after checkpoint loading."""
    if values is None:
        return None
    import torch
    manager = env.unwrapped.action_manager
    start = 0
    indices = None
    for name, width in zip(manager.active_terms, manager.action_term_dim):
        if name == "lower_body_joint_pos" and width == 4:
            indices = list(range(start, start + 3))
        start += width
    policy = runner.alg.policy
    noise_type = policy.noise_std_type
    if indices is None or noise_type not in ("scalar", "log"):
        raise ValueError("Lower command exploration override requires the known four-command action and scalar/log std.")
    parameter = policy.std if noise_type == "scalar" else policy.log_std
    target = torch.tensor(values, device=parameter.device, dtype=parameter.dtype)
    before = parameter.detach()[indices].clone()
    with torch.no_grad():
        parameter[indices] = target if noise_type == "scalar" else target.log()
    return {"action_indices": indices, "commands": ["vx", "vy", "yaw_rate"], "noise_std_type": noise_type,
            "before": (before if noise_type == "scalar" else before.exp()).cpu().tolist(), "after": list(values),
            "actor_mean_changed": False, "height_command_std_changed": False}


def initialize_declared_policy_action(runner, env_cfg) -> dict:
    """Initialize a fresh residual actor to its explicitly declared hold action."""
    import torch
    declared = getattr(env_cfg, "initial_policy_action", None)
    if declared is None:
        return {"applied": False, "reason": "No initial_policy_action declared by the task."}
    action = torch.as_tensor(declared, dtype=torch.float32, device=runner.device)
    if action.shape != (runner.env.num_actions,) or not torch.isfinite(action).all():
        raise ValueError("initial_policy_action must be a finite vector matching the real action dimension.")
    layers = [module for module in runner.alg.policy.actor.modules() if isinstance(module, torch.nn.Linear)]
    if not layers or layers[-1].out_features != len(action) or layers[-1].bias is None:
        raise ValueError("Declared initial action requires a final actor Linear with one bias per action.")
    with torch.no_grad():
        layers[-1].weight.zero_()
        layers[-1].bias.copy_(action)
        declared_noise = getattr(env_cfg, "initial_action_noise_std", None)
        if declared_noise:
            noise = torch.as_tensor(declared_noise, dtype=action.dtype, device=runner.device)
            if noise.shape != action.shape or not torch.isfinite(noise).all() or (noise <= 0).any():
                raise ValueError("Initial per-action standard deviations must be finite, positive and match the action width.")
            if hasattr(runner.alg.policy, "std"):
                runner.alg.policy.std.copy_(noise)
            elif hasattr(runner.alg.policy, "log_std"):
                runner.alg.policy.log_std.copy_(noise.log())
            else:
                raise ValueError("Policy does not expose its exploration standard deviations")
    return {"applied": True, "method": "final actor Linear weight=0 and bias=declared raw hold action",
            "initial_policy_action": action.cpu().tolist(),
            "exploration_init_noise_std": float(runner.cfg["policy"]["init_noise_std"]),
            "per_action_noise_std": list(declared_noise) if declared_noise else None,
            "meaning": "Initial deterministic policy mean only; physical steps still use motor commands and PPO exploration."}


def resolve_resume_checkpoint(args) -> None:
    """Select a saved run without importing mutable workspace task modules."""
    if args.checkpoint is not None or not args.resume:
        return
    candidates = []
    for path in (TRAINING_DIR / "logs" / "rsl_rl").glob("*/*/run_report.json"):
        saved = json.loads(path.read_text())
        if args.task is not None and saved.get("task") != args.task:
            continue
        checkpoints = list(path.parent.glob("model_*.pt"))
        if checkpoints:
            checkpoint = max(checkpoints, key=lambda item: item.stat().st_mtime_ns)
            candidates.append((saved.get("started_utc", path.parent.name), checkpoint))
    if not candidates:
        raise ValueError("No local training checkpoint found for --resume; provide --checkpoint explicitly.")
    args.checkpoint = max(candidates, key=lambda item: item[0])[1]


def derive_bc_training_cfg(env_cfg, parent_report: dict, checkpoint: Path, parent_source: Path) -> dict:
    """Explicitly convert a successful collector's config into standard task 0."""
    from isaaclab.managers import TerminationTermCfg
    from play_task import canonical_config_json

    if (parent_report.get("mode") != "behavior_cloning" or parent_report.get("status") != "completed"
            or parent_report.get("demonstration_eligible") is not True
            or parent_report.get("demonstration_scope") != "stage0_grasp_lift"):
        raise ValueError("--from_bc_task requires a completed BC checkpoint from a validated stage0_grasp_lift expert.")
    if parent_report.get("checkpoint_sha256") != sha256(checkpoint):
        raise ValueError("BC checkpoint weights do not match their training report SHA.")
    if env_cfg.stage != 0 or env_cfg.task_final_phase != 2:
        raise ValueError("BC task derivation currently supports stage 0 grasp/lift only.")
    mdp = sys.modules.get("dual_bottle.mdp")
    if mdp is None or not Path(mdp.__file__).resolve().is_relative_to(parent_source.resolve()):
        raise ValueError("BC task success must bind to the already loaded frozen MDP module.")
    before = env_cfg.to_dict()
    env_cfg.terminations.success = TerminationTermCfg(func=mdp.success, time_out=False)
    env_cfg.episode_length_s = 20.0
    after = env_cfg.to_dict()
    for name in ("actions", "observations", "upper_init_seed", "scene"):
        if canonical_config_json(before[name]) != canonical_config_json(after[name]):
            raise ValueError(f"BC task derivation changed preserved configuration {name}.")
    expected = dict(before)
    expected["terminations"] = dict(before["terminations"])
    expected["terminations"]["success"] = after["terminations"]["success"]
    expected["episode_length_s"] = 20.0
    if canonical_config_json(expected) != canonical_config_json(after):
        raise ValueError("BC task derivation changed fields outside its explicit success/time-limit overrides.")
    return {"mode": "derived_bc_task", "origin_collector_config": str(checkpoint.parent / "params" / "env.yaml"),
            "origin_collector_config_sha256": sha256(checkpoint.parent / "params" / "env.yaml"),
            "overrides": {"terminations.success": {"before": before["terminations"]["success"],
                                                    "after": after["terminations"]["success"]},
                          "episode_length_s": {"before": before["episode_length_s"], "after": 20.0}},
            "preserved": ["source", "actions", "observations", "upper_init_seed", "entire_scene_including_robot_actuation_and_physics"],
            "diagnostic_sensors": "retained unchanged", "full_delivery_success": False}


def runtime_report(args: argparse.Namespace, mode: str, snapshot: Path | None = None) -> dict:
    """Record both distribution versions and actual imported source paths."""
    packages = {}
    for name in ("torch", "numpy", "gymnasium", "tensordict", "tensorboard", "isaacsim", "isaaclab", "agile", "rsl-rl-lib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    repositories = {}
    for name in ("IsaacLab", "WBC-AGILE", "MotionBricks"):
        path = TRAINING_DIR / "vendor" / name
        if not path.exists():
            continue
        result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
        repositories[name] = {"path": str(path), "commit": result.stdout.strip() or None}
    modules = {
        name: {"path": str(getattr(sys.modules[name], "__file__", None)),
               "version": str(getattr(sys.modules[name], "__version__", "unknown"))}
        for name in ("torch", "numpy", "isaaclab", "agile", "rsl_rl", "dual_bottle", "single_bottle") if name in sys.modules
    }
    source_root = snapshot or TRAINING_DIR
    sources = {str(path.relative_to(source_root)): sha256(path)
               for package in ("dual_bottle", "single_bottle", "manipulation", "motion_reference") for path in sorted((source_root / package).rglob("*.py"))}
    for name in ("train_task.py", "play_task.py", "pretrain_bc.py", "policy_vec_wrapper.py"):
        if (source_root / name).is_file():
            sources[name] = sha256(source_root / name)
    snapshot_manifest = json.loads((snapshot / "manifest.json").read_text()) if snapshot else None
    return {"mode": mode, "status": "initializing", "started_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version, "executable": sys.executable,
            "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "packages": packages, "modules": modules, "repositories": repositories,
            "project_source_sha256": sources, "source_snapshot": str(snapshot) if snapshot else None,
            "source_snapshot_manifest": snapshot_manifest,
            "logger": "tensorboard", "network_experiment_logging": False}


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def apply_stage(env_cfg, stage: int | None) -> None:
    if stage is None:
        return
    if callable(getattr(env_cfg, "set_stage", None)):
        env_cfg.set_stage(stage)
    elif hasattr(env_cfg, "stage"):
        env_cfg.stage = stage
    else:
        raise ValueError("The registered task config must expose stage or set_stage(stage).")


def load_task_configs(args, *, play: bool = False):
    # Isaac modules must be imported after AppLauncher has started the app.
    import agile.isaaclab_extras.monkey_patches  # noqa: F401
    import dual_bottle
    import gymnasium as gym
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    dual_bottle.register_envs()
    if args.task.startswith("Saferobot-RightBottle-"):
        import single_bottle
        single_bottle.register_envs()
    cfg_key = "play_env_cfg_entry_point" if play and "play_env_cfg_entry_point" in gym.spec(args.task).kwargs else "env_cfg_entry_point"
    env_cfg = load_cfg_from_registry(args.task, cfg_key)
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    apply_stage(env_cfg, args.stage)
    env_cfg.scene.num_envs = args.num_envs if args.num_envs is not None else env_cfg.scene.num_envs
    if args.seed is not None:
        agent_cfg.seed = args.seed
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = agent_cfg.device = args.device
    agent_cfg.logger = "tensorboard"
    if agent_cfg.algorithm.class_name != "PPO":
        raise ValueError("This entry point requires a PPO task configuration.")
    return env_cfg, agent_cfg


def train(args) -> None:
    parent_report = None
    parent_source = None
    warm_path = args.warm_start_checkpoint.expanduser().resolve(strict=True) if args.warm_start_checkpoint else None
    warm_report = None
    configuration_derivation = None
    room_migration = None
    resume_path = args.checkpoint.expanduser().resolve(strict=True) if args.checkpoint is not None else None
    if resume_path is not None:
        # Import the current restoration helper before prioritizing the frozen
        # packages; actor/task modules themselves come only from parent_source.
        from play_task import prepare_checkpoint, load_checkpoint_configs, load_saved_yaml, canonical_config_json
        parent_report = prepare_checkpoint(args)
        migration=parent_report.get('checkpoint_migration')
        if migration is not None:
            if migration.get('kind')!='append_only_173_to_205' or not migration.get('optimizer_reset_required'):
                raise ValueError('Unsupported architecture-migration checkpoint')
            if not args.reset_optimizer:
                raise ValueError('A173->205 migrated checkpoint has no compatible optimizer; resume explicitly with --reset_optimizer')
            if args.from_bc_task or args.derive_stage is not None:
                raise ValueError('Architecture migration cannot be combined with another task derivation')
            configuration_derivation={'mode':'explicit_append_observation_migration_training',
                'migration_report':str(resume_path.parent/'migration_report.json'),
                'parent_173_checkpoint':migration['parent_checkpoint'],
                'parent_173_checkpoint_sha256':migration['parent_checkpoint_sha256'],
                'observation_schema':4,'observation_dimension':205,'policy_actions':12,
                'optimizer_loaded':False,'strict_resume':False}
        parent_source = resume_path.parent / "source"
        for package in ("dual_bottle", "single_bottle", "manipulation"):
            if any(name == package or name.startswith(package + ".") for name in sys.modules):
                raise RuntimeError(f"{package} was imported before strict checkpoint source selection.")
        sys.path.insert(0, str(parent_source))
        snapshot = None
    else:
        args.task = args.task or "DualBottleDelivery-G1-v0"
        is_skill_task = args.task in ("SafeRobot-DualBottle-Pick-G1-v0", "SafeRobot-DualBottle-Carry-G1-v0", "SafeRobot-DualBottle-Place-G1-v0") or args.task.startswith(("SafeRobot-DualBottle-Fast", "Saferobot-RightBottle-"))
        if is_skill_task:
            # These policies learn from measured state/rewards, never a motion
            # clip. Do not accidentally capture an inherited animation input.
            os.environ.pop("SAFEROBOT_MOTION_REFERENCE", None)
            for name in ("SAFEROBOT_GRASP_SEED", "SAFEROBOT_GRASP_SEED_PHASE", "SAFEROBOT_GRASP_CLOSURE_INIT"):
                os.environ.pop(name, None)
            os.environ["SAFEROBOT_GRASP_SEED"] = str(TRAINING_DIR / "manipulation" / "collisionaware_seed.json")
            os.environ["SAFEROBOT_GRASP_SEED_PHASE"] = "pregrasp"
        if is_skill_task or args.task in ("SafeRobot-DualBottleLift-RSI-G1-v0", "SafeRobot-DualBottle-MotionTracking-G1-v0"):
            os.environ.setdefault("SAFEROBOT_RSI_REFERENCE", str(TRAINING_DIR / "manipulation" / "rsi_reference_states.json"))
            if getattr(args, "allow_room_geometry_change", False):
                # Explicit geometry derivations select the versioned default in
                # the new task config, rather than an inherited room override.
                os.environ.pop("SAFEROBOT_RSI_ROOM", None)
            else:
                os.environ.setdefault("SAFEROBOT_RSI_ROOM", str(TRAINING_DIR / "dual_bottle" / "assets" / "office_training_plane.usdc"))
        if args.task == "SafeRobot-DualBottle-MotionTracking-G1-v0":
            os.environ.setdefault("SAFEROBOT_MOTION_REFERENCE", str(TRAINING_DIR / "motion_reference" / "assets" / "full_delivery_reference.npz"))
        (TRAINING_DIR / "logs").mkdir(exist_ok=True)
        snapshot = Path(tempfile.mkdtemp(prefix=".initializing-source-", dir=TRAINING_DIR / "logs"))
        capture_sources(snapshot, args.physical_pick_bc_report)
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner
    from agile.rl_env.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.io import dump_yaml
    if parent_source is not None:
        env_cfg, agent_cfg, _mapping = load_checkpoint_configs(args)
        expected_env = load_saved_yaml(resume_path.parent / "params" / "env.yaml")
        expected_agent = load_saved_yaml(resume_path.parent / "params" / "agent.yaml")
        expected_env["scene"]["num_envs"] = args.num_envs
        expected_env["sim"]["device"] = expected_agent["device"] = args.device
        apply_config_path_overrides(expected_env, _mapping.get("frozen_input_path_overrides", {}))
        expected_agent["logger"] = "tensorboard"
        if args.seed is not None:
            expected_env["seed"] = expected_agent["seed"] = args.seed
        if canonical_config_json(env_cfg.to_dict()) != canonical_config_json(expected_env):
            raise ValueError("Strict resume did not restore the complete saved environment configuration.")
        if canonical_config_json(agent_cfg.to_dict()) != canonical_config_json(expected_agent):
            raise ValueError("Strict resume did not restore the complete saved PPO agent configuration.")
        check_frozen_sources(parent_source)
        if args.from_bc_task:
            configuration_derivation = derive_bc_training_cfg(env_cfg, parent_report, resume_path, parent_source)
            args.hardware_bounds = True
            configuration_derivation["overrides"]["control.hardware_bounds"] = {
                "before": bool(parent_report.get("hardware_bounds_enabled", False)), "after": True,
                "semantics": "Project raw commands to actual hard-q/affine limits before env.step; lower commands [-1,1]. No change inside this physical domain."}
        elif args.derive_stage is not None:
            configuration_derivation = derive_stage_cfg(env_cfg, args.derive_stage, parent_source)
            args.stage = args.derive_stage
    else:
        env_cfg, agent_cfg = load_task_configs(args)
        capture_frozen_upper_input(env_cfg, snapshot)
        check_sources_unchanged(snapshot)
    if warm_path is not None:
        from play_task import load_saved_yaml, canonical_config_json
        warm_report = json.loads((warm_path.parent / "run_report.json").read_text())
        saved = load_saved_yaml(warm_path.parent / "params/env.yaml")
        current = env_cfg.to_dict()
        check_frozen_sources(warm_path.parent / "source")
        if (warm_report.get("task") != args.task or not hasattr(env_cfg, "skill_name")
                or saved.get("skill_name") != env_cfg.skill_name
                or warm_report.get("animation_reference_enabled") is not False):
            raise ValueError("Control upgrade requires a checkpoint of the same independent non-animation skill")
        for key in ("actions", "observations"):
            if canonical_config_json(saved[key]) != canonical_config_json(current[key]):
                raise ValueError(f"Warm-start sensor/motor mapping changed: {key}")
        from policy_vec_wrapper import is_loaded_walk_config
        if is_loaded_walk_config(env_cfg):
            if (not args.warm_start_actor_only or warm_report.get("task_family") != "right_loaded_walk"
                    or (warm_report.get("observation_dimension"), warm_report.get("action_dimension")) != (143, 12)
                    or not is_loaded_walk_config(type("SavedLoadedConfig", (), saved)())):
                raise ValueError("Loaded-walk upgrade requires explicit same-task143/12 actor-only transfer; upper151/8 weights are incompatible")
        right_task = hasattr(env_cfg, "right_policy_action_dim")
        layout_key = "right_observation_layout" if right_task else "skill_observation_layout"
        expected_layout = dict(saved[layout_key])
        if not right_task and expected_layout.get("schema_version") == 1:
            # This explicit upgrade corrects only the reset action-history
            # values. Feature order, dimensions and live observations agree.
            expected_layout["schema_version"] = 2
            expected_layout["reset_last_action"] = "actual reset upper motor targets expressed in shared affine action mapping, and lower(0,0,0,1)"
        if canonical_config_json(expected_layout) != canonical_config_json(current[layout_key]):
            raise ValueError("Warm-start observation layout changed beyond the declared reset-history correction")
        if canonical_config_json(saved["scene"]["robot"]) != canonical_config_json(current["scene"]["robot"]):
            raise ValueError("Warm-start G1 asset or physical actuator settings changed")
        hashes = lambda values: {Path(k).name: v for k, v in values.items()}
        if saved.get("rsi_reference_sha256") != current.get("rsi_reference_sha256"):
            raise ValueError("Warm-start physical reset data changed")
        if getattr(args, "allow_room_geometry_change", False):
            room_migration = validate_room_geometry_migration(saved, current, warm_report, args.task,
                args.warm_start_actor_only, args.room_geometry_audit)
            capture_migrated_room_inputs(env_cfg, snapshot, room_migration)
            check_sources_unchanged(snapshot)
        elif hashes(saved["rsi_room_asset_sha256"]) != hashes(current["rsi_room_asset_sha256"]):
            raise ValueError("Warm-start office geometry changed; an audited explicit room geometry migration is required")
        configuration_derivation = {"mode": "independent_skill_control_upgrade_warmstart",
            "parent_checkpoint": str(warm_path), "parent_checkpoint_sha256": sha256(warm_path),
            "parent_source_manifest_sha256": sha256(warm_path.parent / "source/manifest.json"),
            "environment_diff": configuration_diff(saved, current),
            "agent_diff": configuration_diff(load_saved_yaml(warm_path.parent / "params/agent.yaml"), agent_cfg.to_dict()),
            "warm_start_mapping_verified": True, "optimizer_loaded": False,
            "reference_tracking": False, "full_delivery_success": False}
        if args.warm_start_actor_only:
            parent_files = json.loads((warm_path.parent / "source/manifest.json").read_text())["files"]
            current_files = json.loads((snapshot / "manifest.json").read_text())["files"]
            configuration_derivation.update(mode="same_task_actor_only_warmstart",
                source_file_diff=configuration_diff(parent_files, current_files),
                parent_reward_semantics=saved.get("right_reward_semantics", "unversioned_v1"),
                new_reward_semantics=current.get("right_reward_semantics"),
                critic_loaded=False, fresh_critic_and_optimizer_required=True)
        if room_migration is not None:
            configuration_derivation.update(mode=room_migration["mode"], room_geometry_migration=room_migration)
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.run_name:
        agent_cfg.run_name = args.run_name
    log_root = TRAINING_DIR / "logs" / "rsl_rl" / agent_cfg.experiment_name
    agent_cfg.resume = resume_path is not None
    if resume_path:
        agent_cfg.load_checkpoint = str(resume_path)
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    if agent_cfg.run_name:
        run_name += "_" + agent_cfg.run_name
    log_dir = log_root / run_name
    log_dir.mkdir(parents=True)
    if parent_source is not None:
        snapshot = Path(shutil.copytree(parent_source, log_dir / "source"))
        manifest = json.loads((snapshot / "manifest.json").read_text())
        manifest["parent_source"] = str(parent_source)
        manifest["parent_source_manifest_sha256"] = sha256(parent_source / "manifest.json")
        for name in ("train_task.py", "play_task.py", "policy_vec_wrapper.py", "native_training_view.py"):
            (snapshot / name).unlink(missing_ok=True)
            shutil.copy2(TRAINING_DIR / name, snapshot / name)
            manifest["files"][name] = sha256(snapshot / name)
        write_report(snapshot / "manifest.json", manifest)
        if manifest.get("grasp_seed"):
            os.environ["SAFEROBOT_GRASP_SEED"] = str(snapshot / manifest["grasp_seed"]["snapshot_path"])
    else:
        snapshot = Path(shutil.move(str(snapshot), str(log_dir / "source")))
    input_path_overrides = redirect_frozen_inputs(env_cfg, snapshot)
    report_path = log_dir / "run_report.json"
    report = runtime_report(args, "train", snapshot)
    report.update(log_dir=str(log_dir), task=args.task, stage=getattr(env_cfg, "stage", args.stage),
                  task_scope=getattr(env_cfg, "task_scope", None), task_final_phase=getattr(env_cfg, "task_final_phase", None),
                  resume_checkpoint=str(resume_path) if resume_path else None,
                  checkpoint_sha256=sha256(resume_path) if resume_path else None)
    if hasattr(env_cfg, "motion_reference_path"):
        report.update(motion_tracking_enabled=True,
                      motion_reference_path=env_cfg.motion_reference_path,
                      motion_reference_sha256=env_cfg.motion_reference_sha256,
                      reference_role="Kinematic motion target; task success is measured from physical execution.",
                      full_delivery_success=False)
    if hasattr(env_cfg, "skill_name"):
        report.update(skill_name=env_cfg.skill_name, independent_skill_policy=True,
                      motion_tracking_enabled=False, animation_reference_enabled=False,
                      reference_role="Measured physical reset states only; no motion targets or tracking loss.",
                      full_delivery_success=False)
    if hasattr(env_cfg, "right_policy_action_dim"):
        report.update(task_family="right_single_bottle", target_hand="right", target_bottle_index=1,
                      reference_role="Natural ungrasped tabletop reset; physical state feedback only.",
                      independent_skill_policy=bool(env_cfg.right_pick_only),
                      left_arm_role="Natural relaxed posture; no left-bottle grasp target.",
                      full_pick_carry_stop_validated=False)
        from policy_vec_wrapper import is_loaded_walk_config
        if is_loaded_walk_config(env_cfg):
            report.update(task_family="right_loaded_walk", learned_lower_residual=True,
                          independent_skill_policy=True, policy_observation_kind=env_cfg.right_observation_layout["kind"],
                          frozen_upper_source=env_cfg.loaded_walk_upper_source,
                          frozen_upper_checkpoint=env_cfg.frozen_upper_checkpoint if env_cfg.loaded_walk_upper_source == "frozen_pick_policy" else None,
                          frozen_upper_checkpoint_sha256=env_cfg.frozen_upper_checkpoint_sha256 if env_cfg.loaded_walk_upper_source == "frozen_pick_policy" else None,
                          upper_policy_optimized=False,
                          reference_role="Natural tabletop fixed upper controller and physical payload feedback; learned leg residual around frozen AGILE teacher.")
    new_domain_override = args.hardware_bounds and not (parent_report or {}).get("hardware_bounds_enabled", False)
    report.update(effective_seed=env_cfg.seed, strict_checkpoint_restore=parent_source is not None and configuration_derivation is None and not new_domain_override,
                  checkpoint_mapping_verified=parent_source is not None,
                  frozen_source_restore=parent_source is not None,
                  configuration_mode=configuration_derivation["mode"] if configuration_derivation else ("derived_hardware_bounds" if new_domain_override and parent_source else ("strict_resume" if parent_source else "fresh_training")),
                  configuration_derivation=configuration_derivation,
                  derived_training_cfg_file=str(log_dir / "params" / "env.yaml") if configuration_derivation else None,
                  parent_source=str(parent_source) if parent_source else None,
                  parent_training_report=str(resume_path.parent / "run_report.json") if resume_path else None,
                  parent_source_manifest_sha256=sha256(parent_source / "manifest.json") if parent_source else None,
                  executed_train_entry=str(Path(__file__).resolve()), executed_train_entry_sha256=sha256(Path(__file__).resolve()),
                  restoration_helper=str(TRAINING_DIR / "play_task.py"), restoration_helper_sha256=sha256(TRAINING_DIR / "play_task.py"))
    report.update(hardware_bounds_enabled=bool(args.hardware_bounds), control_domain_override=bool(new_domain_override))
    report["frozen_input_path_overrides"] = input_path_overrides
    if configuration_derivation:
        write_report(log_dir / "configuration_derivation.json", configuration_derivation)
    write_report(report_path, report)
    print("TRAINING_RUN", json.dumps({"log_dir": str(log_dir), "report": str(report_path), "stage": report["stage"]}), flush=True)
    dump_yaml(str(log_dir / "params" / "env.yaml"), env_cfg)
    dump_yaml(str(log_dir / "params" / "agent.yaml"), agent_cfg)
    env = None
    runner = None
    action_domain = None
    started = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        if args.native_training_view:
            # Keep params/env.yaml as the verified checkpoint configuration.
            # This startup-only override builds USD offscreen before attachment;
            # it changes neither the physical scene nor any training parameter.
            baseline_cfg = env_cfg.to_dict()
            previous_stage_in_memory = env_cfg.sim.create_stage_in_memory
            env_cfg.sim.create_stage_in_memory = True
            startup_diff = configuration_diff(baseline_cfg, env_cfg.to_dict())
            if any(item["path"] != "sim.create_stage_in_memory" for item in startup_diff):
                raise RuntimeError("Native startup override changed an unexpected environment parameter")
            report["native_training_bootstrap_override"] = {
                "path": "sim.create_stage_in_memory", "before": previous_stage_in_memory, "after": True,
                "category": "USD stage construction and GUI attachment only",
                "complete_environment_diff": startup_diff,
                "numeric_physics_action_observation_reward_configuration_unchanged": True,
                "verified_checkpoint_config": str(log_dir / "params" / "env.yaml"),
                "runtime_config": str(log_dir / "params" / "env.native_gui_runtime.yaml"),
            }
            dump_yaml(str(log_dir / "params" / "env.native_gui_runtime.yaml"), env_cfg)
            write_report(report_path, report)
            print("NATIVE_VIEW startup_override", json.dumps(report["native_training_bootstrap_override"]), flush=True)
            from native_training_view import suspend_native_training_view, hide_clones_before_stage_attachment
            suspended_viewport = suspend_native_training_view()
            with hide_clones_before_stage_attachment(env_cfg.scene.num_envs) as preattachment_view:
                env = gym.make(args.task, cfg=env_cfg)
        else:
            env = gym.make(args.task, cfg=env_cfg)
        if args.native_training_view:
            from native_training_view import configure_native_training_view
            report["native_training_view"] = configure_native_training_view(env.unwrapped, suspended_viewport)
            report["native_training_view"]["preattachment_visibility"] = preattachment_view
            write_report(report_path, report)
        if args.hardware_bounds or hasattr(env.unwrapped, "rsi_hardware_domain"):
            from play_task import wrap_hardware_action_domain
            env, action_domain = wrap_hardware_action_domain(env, parent_report)
            report.update(action_domain.summary())
            report["hardware_domain_implementation"] = "task_internal" if hasattr(env.unwrapped, "rsi_hardware_domain") else "entry_wrapper"
            write_report(log_dir / "params" / "action_domain.json", action_domain.domain)
        from policy_vec_wrapper import make_policy_vec_env
        if getattr(env_cfg,"right_pick_reset_randomization_enabled",False):
            from single_bottle.pick_reset_randomization import prepare_training_reset_state
            report["pick_reset_randomization_restore"]=prepare_training_reset_state(env.unwrapped,resume_path)
        env = make_policy_vec_env(env, clip_actions=agent_cfg.clip_actions)
        if hasattr(env.unwrapped, "frozen_upper_policy") and env.unwrapped.frozen_upper_policy is not None:
            report["frozen_upper_provider"] = env.unwrapped.frozen_upper_policy.summary()
        if parent_source is not None:
            check_frozen_sources(parent_source)
            if env.num_obs != parent_report["observation_dimension"] or env.num_actions != parent_report["action_dimension"]:
                raise ValueError("Restored environment observation/action dimensions differ from the parent checkpoint.")
        else:
            check_sources_unchanged(snapshot)
        if getattr(env_cfg, "loaded_walk_masked_ppo", False):
            import rsl_rl.runners.on_policy_runner as runner_module
            import importlib.util
            optimizer_path = snapshot / "single_bottle/loaded_walk_ppo.py"
            expected_optimizer_sha = json.loads((snapshot / "manifest.json").read_text())["files"]["single_bottle/loaded_walk_ppo.py"]
            if sha256(optimizer_path) != expected_optimizer_sha:
                raise ValueError("Frozen masked-PPO source hash differs from the run manifest")
            spec = importlib.util.spec_from_file_location("saferobot_frozen_loaded_walk_ppo", optimizer_path)
            loaded_walk_ppo = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded_walk_ppo)
            runner_module.PPO = loaded_walk_ppo.LoadedWalkMaskedPPO
            report["loaded_walk_optimizer"] = {"implementation": "LoadedWalkMaskedPPO",
                "source_sha256": expected_optimizer_sha,
                "actor_credit": "only physically enabled pre-step decisions",
                "critic_credit": "all trajectory transitions",
                "uniform_reward_scale": env_cfg.loaded_walk_reward_scale}
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
        resume_infos = None
        report["initialization"] = ({"applied": False, "reason": "Checkpoint parameters preserved; fresh initial action not reapplied."}
                                    if resume_path or warm_path else initialize_declared_policy_action(runner, env_cfg))
        if args.warm_start_actor_only:
            report["initialization"] = {"applied": False,
                "reason": "Exact parent actor mean/input normalization; fresh critic and optimizer; exploration std from new policy config."}
        if args.physical_pick_bc_report is not None:
            if resume_path is not None or getattr(env_cfg, "skill_name", None) != "pick":
                raise ValueError("Physical pickup BC initialization is only valid for a fresh independent pick actor")
            from dual_bottle.skill_bc import initialize_pick_from_physical_demo
            manifest = json.loads((snapshot / "manifest.json").read_text())
            evidence_path = snapshot / manifest["physical_pick_bc"]["report_snapshot_path"]
            report["physical_pick_bc_initialization"] = initialize_pick_from_physical_demo(runner, env_cfg, evidence_path)
            check_frozen_sources(snapshot)
        runner.add_git_repo_to_log(__file__)
        if resume_path:
            from policy_vec_wrapper import validate_policy_network_dimensions
            data = torch.load(resume_path, map_location="cpu", weights_only=False)
            normalizer = data.get("obs_norm_state_dict") if agent_cfg.empirical_normalization else None
            validate_policy_network_dimensions(data["model_state_dict"], env.num_obs, env.num_actions, normalizer)
            del data
            resume_infos = runner.load(str(resume_path), load_optimizer=not args.reset_optimizer)
        elif warm_path:
            if env.num_obs != warm_report["observation_dimension"] or env.num_actions != warm_report["action_dimension"]:
                raise ValueError("Warm-start native policy dimensions changed")
            if args.warm_start_actor_only:
                transfer = load_actor_only_warm_start(runner, warm_path, agent_cfg.policy.init_noise_std)
                report["actor_only_warm_start"] = transfer
                report["configuration_derivation"].update(transfer)
                if room_migration is not None:
                    report["configuration_derivation"]["actor_transfer_mode"] = transfer["mode"]
                    report["configuration_derivation"]["mode"] = room_migration["mode"]
                write_report(log_dir / "configuration_derivation.json", report["configuration_derivation"])
                report["warm_start_parent_iteration"] = transfer["parent_iteration"]
            else:
                runner.load(str(warm_path), load_optimizer=False)
                report["warm_start_parent_iteration"] = runner.current_learning_iteration
            runner.current_learning_iteration = 0
        if getattr(env_cfg, "loaded_walk_masked_ppo", False):
            from single_bottle.loaded_walk_curriculum import (install_curriculum_checkpoint_save,
                restore_curriculum_checkpoint_difficulty)
            curriculum = env.unwrapped.loaded_walk_curriculum
            if resume_path:
                report["curriculum_difficulty_restore"] = restore_curriculum_checkpoint_difficulty(
                    curriculum, resume_infos, allow_missing=False)
            else:
                report["curriculum_difficulty_restore"] = {
                    "restored": False, "reason": "explicit new-code initialization or actor-only warm-start"}
            install_curriculum_checkpoint_save(runner, curriculum)
        report["exploration_std_override"] = override_lower_command_std(runner, env, args.lower_command_std)
        if getattr(env_cfg,"right_pick_reset_randomization_enabled",False):
            from single_bottle.pick_reset_randomization import install_checkpoint_save, get_randomizer
            install_checkpoint_save(runner,env.unwrapped)
            report["pick_reset_randomization_after_initial_reset"]=get_randomizer(env.unwrapped).summary()
        report.update(status="training", observation_dimension=env.num_obs, action_dimension=env.num_actions,
                      num_envs=env.num_envs, control_dt=env.unwrapped.step_dt,
                      initial_iteration=runner.current_learning_iteration, ppo_updates_requested=agent_cfg.max_iterations)
        write_report(report_path, report)
        if args.native_training_view:
            from native_training_view import capture_after_first_training_step
            capture_after_first_training_step(env, log_dir / "nativeviewportfirstframe.png",
                report["native_training_view"], lambda: write_report(report_path, report))
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
        report.update(status="completed", final_iteration=runner.current_learning_iteration,
                      checkpoints=[str(path) for path in sorted(log_dir.glob("model_*.pt"))])
    except BaseException as error:
        report.update(status="failed", exception=repr(error))
        raise
    finally:
        report["wall_seconds"] = time.monotonic() - started
        if action_domain is not None:
            report.update(action_domain.summary())
        write_report(report_path, report)
        if runner is not None and runner.writer is not None:
            runner.writer.flush()
            runner.writer.close()
        if env is not None:
            env.close()


def main() -> None:
    configure_local_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", help="Fresh default: DualBottleDelivery-G1-v0. Resume defaults to the checkpoint task.")
    parser.add_argument("--num_envs", type=int, default=1000)
    parser.add_argument("--native_training_view", action="store_true",
                        help="Show actual PPO training in the local Isaac viewport; render environment 0 only")
    parser.add_argument("--max_iterations", type=int, help="PPO updates in this invocation; additional updates when resuming.")
    parser.add_argument("--resume", action="store_true", help="Resume the latest run, or the explicit --checkpoint.")
    parser.add_argument("--checkpoint", type=Path, help="Local PPO checkpoint; implies resume.")
    parser.add_argument("--reset_optimizer", action="store_true", help="Load policy/normalizers but start a new PPO optimizer.")
    parser.add_argument("--from_bc_task", action="store_true",
                        help="Explicitly derive standard task0 success termination and 20s episodes from an eligible BC checkpoint; preserves frozen mappings/physics.")
    parser.add_argument("--hardware_bounds", action="store_true",
                        help="Bound raw commands using actual joint hard limits; automatic for --from_bc_task and inherited bounded checkpoints.")
    parser.add_argument("--stage", type=int, help="Task curriculum stage.")
    parser.add_argument("--derive_stage", type=int, choices=range(5),
                        help="Explicitly derive a new curriculum stage from the checkpoint's frozen config; preserves exact observation/action mappings and weights.")
    parser.add_argument("--lower_command_std", type=float, nargs=3, metavar=("VX", "VY", "YAW"),
                        help="With --derive_stage, explicitly replace only lower vx/vy/yaw exploration std after loading; height std and actor mean are preserved.")
    parser.add_argument("--seed", type=int, help="Explicit random seed override; otherwise restore checkpoint/task seed.")
    parser.add_argument("--run_name", default="")
    parser.add_argument("--physical_pick_bc_report", type=Path,
                        help="Explicit real-physics grasp/lift supervision for a fresh independent pick actor; no animation tracking.")
    parser.add_argument("--warm_start_checkpoint", type=Path,
                        help="Explicit same-skill policy transfer to current physical control code; records all config changes, fresh PPO optimizer.")
    parser.add_argument("--warm_start_actor_only", action="store_true",
                        help="With --warm_start_checkpoint, transfer exact compatible actor/input normalization; fresh critic, optimizer and value statistics, exploration std from new config.")
    parser.add_argument("--allow_room_geometry_change", action="store_true",
                        help="Explicit audited initial15cm or additional30cm room derivation for same-task143/12 loaded-walk actor-only warm start; strict resume is unchanged.")
    parser.add_argument("--room_geometry_audit", type=Path,
                        help="Required with --allow_room_geometry_change: passed geometry JSON binding old/new office USD hashes and preserved physical invariants.")
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.native_training_view and args.headless:
        parser.error("--native_training_view cannot be combined with --headless")
    if args.warm_start_actor_only and args.warm_start_checkpoint is None:
        parser.error("--warm_start_actor_only requires --warm_start_checkpoint")
    if args.allow_room_geometry_change != (args.room_geometry_audit is not None):
        parser.error("--allow_room_geometry_change and --room_geometry_audit must be supplied together")
    if args.allow_room_geometry_change and (not args.warm_start_actor_only or args.warm_start_checkpoint is None
                                           or args.checkpoint is not None or args.resume):
        parser.error("Room geometry migration requires actor-only warm start and cannot be used with strict resume")
    if args.room_geometry_audit is not None and not args.room_geometry_audit.expanduser().is_file():
        parser.error("Room geometry audit file does not exist")
    if args.warm_start_checkpoint is not None and (args.checkpoint is not None or args.resume or args.physical_pick_bc_report is not None or args.from_bc_task or args.derive_stage is not None):
        parser.error("--warm_start_checkpoint cannot be combined with resume, BC initialization or curriculum derivation")
    if args.physical_pick_bc_report is not None and (args.task != "SafeRobot-DualBottle-Pick-G1-v0" or args.checkpoint is not None or args.resume):
        parser.error("--physical_pick_bc_report requires a fresh SafeRobot-DualBottle-Pick-G1-v0 task")
    try:
        resolve_resume_checkpoint(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.from_bc_task and args.checkpoint is None:
        parser.error("--from_bc_task requires an explicit or resolved BC --checkpoint")
    if args.derive_stage is not None and (args.checkpoint is None or args.stage is not None or args.from_bc_task):
        parser.error("--derive_stage requires a checkpoint and cannot be combined with --stage or --from_bc_task")
    if args.lower_command_std is not None and (args.derive_stage is None or any(not 0 < value < float("inf") for value in args.lower_command_std)):
        parser.error("--lower_command_std requires --derive_stage and three finite positive standard deviations")
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num_envs must be positive")
    if args.max_iterations is not None and args.max_iterations < 1:
        parser.error("--max_iterations must be positive")
    if args.checkpoint and not args.checkpoint.expanduser().is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    launcher = AppLauncher(args)
    try:
        train(args)
    except BaseException:
        print("TRAIN_FAILED", traceback.format_exc(), flush=True)
        launcher.app.app.post_quit(1)
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
