#!/usr/bin/env python3
"""Run a trained PPO checkpoint in Isaac and optionally record its real viewport."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from train_task import TRAINING_DIR, configure_local_logging, redirect_frozen_inputs, runtime_report, sha256, write_report


def load_saved_yaml(path: Path) -> dict:
    """Read Isaac's YAML tuple/slice values without enabling arbitrary objects."""
    import yaml

    class ConfigLoader(yaml.FullLoader):
        pass

    ConfigLoader.add_constructor("tag:yaml.org,2002:python/object/apply:builtins.slice",
                                 lambda loader, node: slice(*loader.construct_sequence(node)))
    return yaml.load(path.read_text(), Loader=ConfigLoader)


def canonical_config_json(value) -> str:
    def encode(item):
        if isinstance(item, slice):
            return {"__slice__": [item.start, item.stop, item.step]}
        raise TypeError(f"Unsupported configuration value: {type(item).__name__}")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=encode)


def configure_loaded_walk_evaluation_curriculum(env_cfg, checkpoint_data, requested_level=None):
    """Derive one fixed evaluation difficulty from saved per-environment levels."""
    import torch

    if not getattr(env_cfg, "loaded_walk_curriculum_enabled", False):
        if requested_level is not None:
            raise ValueError("--loaded_walk_curriculum_level requires a curriculum-enabled loaded-walk checkpoint")
        return None
    if requested_level is not None and requested_level not in (0, 1, 2):
        raise ValueError("--loaded_walk_curriculum_level must be 0, 1 or 2")
    infos = checkpoint_data.get("infos") or {}
    if not isinstance(infos, dict):
        raise ValueError("Loaded-walk checkpoint infos must be a mapping")
    saved = infos.get("loaded_walk_curriculum_difficulty")
    histogram = None
    if saved is not None:
        if (not isinstance(saved, dict) or saved.get("schema") != "loaded_walk_curriculum_difficulty"
                or saved.get("version") != 1):
            raise ValueError("Unsupported saved loaded-walk curriculum difficulty schema/version")
        tensors = saved.get("tensors")
        levels = tensors.get("level") if isinstance(tensors, dict) else None
        if (not isinstance(levels, torch.Tensor) or levels.dtype != torch.long or levels.ndim != 1
                or not levels.numel() or bool(((levels < 0) | (levels > 2)).any())):
            raise ValueError("Saved loaded-walk curriculum levels must be a nonempty integer vector in [0, 2]")
        values, counts = levels.cpu().unique(return_counts=True)
        histogram = {str(int(level)): int(count) for level, count in zip(values, counts)}
    if requested_level is None:
        if histogram is None or len(histogram) != 1:
            raise ValueError("Checkpoint curriculum levels are missing or mixed; pass --loaded_walk_curriculum_level {0,1,2} for an explicit fixed evaluation difficulty")
        level = int(next(iter(histogram)))
        selection = "inferred_from_unanimous_saved_levels"
    else:
        level = requested_level
        selection = "explicit_cli_fixed_evaluation_level"
    before = {"loaded_walk_curriculum_initial_level": env_cfg.loaded_walk_curriculum_initial_level,
              "loaded_walk_curriculum_adaptive": env_cfg.loaded_walk_curriculum_adaptive}
    env_cfg.loaded_walk_curriculum_initial_level = level
    env_cfg.loaded_walk_curriculum_adaptive = False
    after = {"loaded_walk_curriculum_initial_level": level, "loaded_walk_curriculum_adaptive": False}
    return {"mode": "fixed_loaded_walk_evaluation_difficulty", "selection": selection,
            "requested_level": requested_level, "evaluation_level": level,
            "saved_level_histogram": histogram,
            "configuration_diff": [{"path": name, "before": value, "after": after[name]}
                                   for name, value in before.items() if value != after[name]],
            "meaning": "Evaluation difficulty is fixed across playback environments; checkpoint actor, observation/action mapping and hardware bounds are preserved."}


def right_checkpoint_mapping_names(saved_env):
    """Include the lower controller and exact fixed upper source in restores."""
    names = []
    if "right_observation_layout" in saved_env:
        names += ["right_observation_layout", "right_policy_action_dim", "right_policy_observation_dim"]
    names += [name for name in saved_env if name.startswith(("loaded_walk_", "frozen_upper_", "right_pick_reset_randomization_"))]
    return names


def prepare_checkpoint(args) -> dict:
    """Validate a local run and restore its inputs before task modules load."""
    args.checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    run = args.checkpoint.parent
    for path in (run / "source" / "manifest.json", run / "params" / "env.yaml",
                 run / "params" / "agent.yaml", run / "run_report.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint reproducibility input is missing: {path}")
    report = json.loads((run / "run_report.json").read_text())
    manifest = json.loads((run / "source" / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        path = run / "source" / name
        if sha256(path) != expected:
            raise ValueError(f"Checkpoint source SHA mismatch: {path}")
    for item in manifest.get("frozen_upper_policy", {}).get("files", []):
        if sha256(run / "source" / item["snapshot_path"]) != item["sha256"]:
            raise ValueError(f"Checkpoint frozen upper input SHA mismatch: {item['snapshot_path']}")
    for name, saved in report["repositories"].items():
        actual = subprocess.run(["git", "-C", str(TRAINING_DIR / "vendor" / name), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True).stdout.strip()
        if actual != saved["commit"]:
            raise ValueError(f"{name} changed: checkpoint uses {saved['commit']}, current source is {actual}")
    for name, value in manifest["environment"].items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    seed = manifest["grasp_seed"]
    if seed:
        path = run / "source" / seed["snapshot_path"]
        if sha256(path) != seed["sha256"]:
            raise ValueError(f"Checkpoint seed JSON SHA mismatch: {path}")
        os.environ["SAFEROBOT_GRASP_SEED"] = str(path)
    reference = manifest.get("rsi_reference")
    if reference:
        path = run / "source" / reference["snapshot_path"]
        if sha256(path) != reference["sha256"]:
            raise ValueError(f"Checkpoint RSI reference SHA mismatch: {path}")
        os.environ["SAFEROBOT_RSI_REFERENCE"] = str(path)
    handoff = manifest.get("fast_handoff_bank")
    if handoff:
        path = run / "source" / handoff["snapshot_path"]
        if sha256(path) != handoff["sha256"]:
            raise ValueError("Checkpoint compact handoff bank SHA mismatch")
        for item in handoff.get("files", []):
            if sha256(run / "source" / item["snapshot_path"]) != item["sha256"]:
                raise ValueError("Checkpoint compact handoff provenance changed")
        os.environ["SAFEROBOT_FAST_HANDOFF_BANK"] = str(path)
    motion = manifest.get("motion_reference")
    if motion:
        for item in motion["files"]:
            if sha256(run / "source" / item["snapshot_path"]) != item["sha256"]:
                raise ValueError(f"Checkpoint motion reference/provenance SHA mismatch: {item['snapshot_path']}")
        os.environ["SAFEROBOT_MOTION_REFERENCE"] = str(run / "source" / motion["snapshot_path"])
    office = manifest.get("office_assets")
    for item in manifest.get("physical_pick_bc", {}).get("files", []):
        if sha256(run / "source" / item["snapshot_path"]) != item["sha256"]:
            raise ValueError(f"Checkpoint physical supervision evidence changed: {item['snapshot_path']}")
    if office:
        for item in office["files"]:
            if sha256(run / "source" / item["snapshot_path"]) != item["sha256"]:
                raise ValueError(f"Checkpoint office asset SHA mismatch: {item['snapshot_path']}")
        os.environ["SAFEROBOT_RSI_ROOM"] = str(run / "source" / office["entry"])
    args.frozen_input_snapshot = run / "source"
    if args.task is not None and args.task != report["task"]:
        raise ValueError(f"Checkpoint task is {report['task']}; --task was {args.task}")
    if args.stage is not None and args.stage != report["stage"]:
        raise ValueError(f"Checkpoint curriculum stage is {report['stage']}; --stage was {args.stage}")
    args.task = report["task"]
    args.stage = report["stage"]
    if report.get("hardware_bounds_enabled"):
        args.hardware_bounds = True
    return report


def load_checkpoint_configs(args):
    """Restore saved configuration, including exact joint scales and offsets."""
    import agile.isaaclab_extras.monkey_patches  # noqa: F401
    import dual_bottle
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    print("PLAY_CONFIG_STAGE register_task", flush=True)
    dual_bottle.register_envs()
    if args.task.startswith("Saferobot-RightBottle-"):
        import single_bottle
        single_bottle.register_envs()
    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    print("PLAY_CONFIG_STAGE load_env_yaml", flush=True)
    saved_env = load_saved_yaml(args.checkpoint.parent / "params" / "env.yaml")
    print("PLAY_CONFIG_STAGE load_agent_yaml", flush=True)
    saved_agent = load_saved_yaml(args.checkpoint.parent / "params" / "agent.yaml")
    print("PLAY_CONFIG_STAGE restore_env", flush=True)
    # Reconstruct stage-specific typed scene fields before recursive YAML merge.
    # Source and inputs have already been selected from the parent snapshot.
    if saved_env.get("stage") is not None and callable(getattr(env_cfg, "set_stage", None)):
        env_cfg.set_stage(saved_env["stage"])
    if "rsi_room_asset_sha256" in saved_env:
        current_hashes = {Path(path).name: value for path, value in env_cfg.rsi_room_asset_sha256.items()}
        saved_hashes = {Path(path).name: value for path, value in saved_env["rsi_room_asset_sha256"].items()}
        if saved_hashes != current_hashes:
            raise ValueError("Saved RSI office hashes differ from the verified frozen input files.")
        # Absolute metadata keys differ after snapshot relocation; establish
        # the saved dictionary schema, then audit and redirect after merge.
        env_cfg.rsi_room_asset_sha256 = dict(saved_env["rsi_room_asset_sha256"])
    # The physical demonstrator adds only read-only per-body table sensors.
    # Recreate their known configuration type before the strict YAML merge.
    from isaaclab.sensors import ContactSensorCfg
    sensor_class = "isaaclab.sensors.contact_sensor.contact_sensor:ContactSensor"
    for name, value in saved_env["scene"].items():
        if not name.startswith("validate_table_contact_"):
            continue
        suffix = name.removeprefix("validate_table_contact_")
        if not suffix.isdigit() or not isinstance(value, dict) or value.get("class_type") != sensor_class:
            raise ValueError(f"Unsupported dynamic diagnostic sensor schema: {name}")
        if not hasattr(env_cfg.scene, name):
            setattr(env_cfg.scene, name, ContactSensorCfg(prim_path=value["prim_path"],
                                                        filter_prim_paths_expr=value["filter_prim_paths_expr"]))
        elif not isinstance(getattr(env_cfg.scene, name), ContactSensorCfg):
            raise ValueError(f"Diagnostic sensor name conflicts with an existing scene field: {name}")
    # Isaac's recursive update rejects int values over a default None field.
    # The seed is an explicit run setting and was assigned before train dump.
    env_cfg.seed = saved_env["seed"]
    env_cfg.from_dict(saved_env)
    print("PLAY_CONFIG_STAGE restore_agent", flush=True)
    agent_cfg.from_dict(saved_agent)
    print("PLAY_CONFIG_STAGE verify_mappings", flush=True)
    restored = env_cfg.to_dict()
    mapping_names = ["actions", "observations"]
    if "upper_init_seed" in saved_env:
        mapping_names.append("upper_init_seed")
    mapping_names += right_checkpoint_mapping_names(saved_env)
    mapping = {name: saved_env[name] for name in mapping_names}
    for name, expected in mapping.items():
        if canonical_config_json(restored[name]) != canonical_config_json(expected):
            raise ValueError(f"Checkpoint {name} mapping was not restored exactly.")
    if canonical_config_json(restored["scene"]) != canonical_config_json(saved_env["scene"]):
        raise ValueError("Checkpoint scene, including read-only diagnostic sensors, was not restored exactly.")
    if getattr(args, "frozen_input_snapshot", None):
        mapping["frozen_input_path_overrides"] = redirect_frozen_inputs(env_cfg, args.frozen_input_snapshot)
    if args.seed is not None:
        env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = agent_cfg.device = args.device
    agent_cfg.logger = "tensorboard"
    return env_cfg, agent_cfg, mapping


def raw_position_bounds(hard_limits, scale, offset):
    """Translate actual motor position limits through its existing affine map."""
    import torch
    if not torch.isfinite(scale).all() or (scale == 0).any():
        raise ValueError("Hardware action bounds require finite, nonzero motor scales.")
    first = (hard_limits[..., 0] - offset) / scale
    second = (hard_limits[..., 1] - offset) / scale
    return torch.minimum(first, second), torch.maximum(first, second)


class HardwareActionDomain:
    """Project commands into physical motor limits before last_action is stored."""

    def __init__(self, raw):
        import torch
        self.torch = torch
        manager = raw.action_manager
        if set(manager.active_terms) != {"upper_body_joint_pos", "lower_body_joint_pos"}:
            raise ValueError("Hardware bounds support the named 31-upper/4-lower task only.")
        upper = manager.get_term("upper_body_joint_pos")
        lower = manager.get_term("lower_body_joint_pos")
        if upper.action_dim != 31 or lower.action_dim != 4:
            raise ValueError("Hardware bounds require 31 upper motor targets and 4 lower commands.")
        limits = raw.scene["robot"].data.joint_pos_limits[:, upper._joint_ids].clone()
        if upper.cfg.clip is not None:
            limits[..., 0] = torch.maximum(limits[..., 0], upper._clip[..., 0])
            limits[..., 1] = torch.minimum(limits[..., 1], upper._clip[..., 1])
        scale = torch.as_tensor(upper._scale, device=raw.device).expand(raw.num_envs, 31)
        offset = torch.as_tensor(upper._offset, device=raw.device).expand(raw.num_envs, 31)
        upper_min, upper_max = raw_position_bounds(limits, scale, offset)
        self.lower = torch.empty(raw.num_envs, 35, device=raw.device)
        self.upper = torch.empty_like(self.lower)
        names = []
        cursor = 0
        for name, dim in zip(manager.active_terms, manager.action_term_dim):
            if name == "upper_body_joint_pos":
                self.lower[:, cursor:cursor + dim], self.upper[:, cursor:cursor + dim] = upper_min, upper_max
                names.extend(upper._joint_names)
            else:
                self.lower[:, cursor:cursor + dim], self.upper[:, cursor:cursor + dim] = -1., 1.
                names.extend(["lower_vx", "lower_vy", "lower_wz", "lower_height"])
            cursor += dim
        if not torch.isfinite(self.lower).all() or not torch.isfinite(self.upper).all() or (self.lower > self.upper).any():
            raise ValueError("Actual motor/clip limits do not define a finite physical action domain.")
        if not torch.equal(self.lower, self.lower[:1].expand_as(self.lower)) or not torch.equal(self.upper, self.upper[:1].expand_as(self.upper)):
            raise ValueError("Strict hardware domain persistence currently requires identical joint limits across clones.")
        self.domain = {"action_order": names, "raw_lower": self.lower[0].cpu().tolist(),
                       "raw_upper": self.upper[0].cpu().tolist(),
                       "semantics": "Upper raw=(hard motor q limit-offset)/scale intersected with configured motor clip; lower commands [-1,1]. Applied before env.step so last_action is bounded."}
        self.clipped_values = torch.zeros((), dtype=torch.long, device=raw.device)
        self.clipped_env_steps = torch.zeros_like(self.clipped_values)
        self.maximum_raw = torch.zeros((), device=raw.device)
        self.maximum_correction = torch.zeros_like(self.maximum_raw)
        self.last_applied = None

    def apply(self, action):
        torch = self.torch
        if not torch.isfinite(action).all():
            raise RuntimeError("Non-finite policy commands rejected before the physical step.")
        bounded = torch.clamp(action, min=self.lower, max=self.upper)
        clipped = bounded != action
        self.clipped_values.add_(clipped.sum())
        self.clipped_env_steps.add_(clipped.any(dim=-1).sum())
        self.maximum_raw.copy_(torch.maximum(self.maximum_raw, action.abs().max()))
        self.maximum_correction.copy_(torch.maximum(self.maximum_correction, (bounded - action).abs().max()))
        self.last_applied = bounded.detach().clone()
        return bounded

    def summary(self):
        return {"hardware_bounds_enabled": True, "hardware_action_domain": self.domain,
                "hardware_clipped_action_values": int(self.clipped_values.item()),
                "hardware_clipped_environment_steps": int(self.clipped_env_steps.item()),
                "maximum_preclip_action_absolute": float(self.maximum_raw.item()),
                "maximum_hardware_clip_correction": float(self.maximum_correction.item())}


def wrap_hardware_action_domain(env, parent_report=None):
    import gymnasium as gym
    import torch
    internal_domain = getattr(env.unwrapped, "rsi_hardware_domain", None)
    domain = internal_domain if internal_domain is not None else HardwareActionDomain(env.unwrapped)
    if parent_report and parent_report.get("hardware_bounds_enabled"):
        expected = parent_report["hardware_action_domain"]
        if expected["action_order"] != domain.domain["action_order"]:
            raise ValueError("Inherited hardware action order changed.")
        for key in ("raw_lower", "raw_upper"):
            if not torch.allclose(torch.tensor(expected[key]), torch.tensor(domain.domain[key]), atol=1e-6, rtol=1e-6):
                raise ValueError("Inherited hardware action limits changed.")

    if internal_domain is not None:
        return env, domain

    class BoundedCommands(gym.ActionWrapper):
        def action(self, action):
            return domain.apply(action)

    return BoundedCommands(env), domain


def normalized_observation_diagnostic(runner, observations):
    normalized = runner.obs_normalizer(observations)
    width = normalized.shape[-1]
    indices = normalized.abs().flatten().topk(min(12, normalized.numel())).indices
    entries = []
    for flat_index in indices.cpu().tolist():
        env_index, index = divmod(flat_index, width)
        entries.append({"env": env_index, "index": index,
                        "normalized": float(normalized[env_index, index].item()),
                        "raw": float(observations[env_index, index].item())})
    return {"normalized_observation_absolute_max": float(normalized.abs().max().item()),
            "top_normalized_observation_features": entries}


def diagnostic_policy_action(action, enabled=False):
    """Evaluation-only ablation; preserve arms/grip/height and the input tensor."""
    if not enabled:return action
    if action.ndim!=2 or action.shape[1]!=12:raise ValueError('Navigation ablation requires action12')
    result=action.clone();result[:,8:11]=0.
    return result


def evaluation_navigation_values(root_state, origins, state, fast_state, motor_action, waypoints, turn_threshold=.30):
    """Pure extraction from already-read state; never advances sensors/ticks."""
    import torch
    n=root_state.shape[0]
    if root_state.shape!=(n,13) or origins.shape!=(n,3):raise ValueError('Expected root13 and origin3 per environment')
    q=root_state[:,3:7]
    yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()))
    out={'root_local_xyz':(root_state[:,:3]-origins).detach().cpu().tolist(),
        'root_yaw_rad':yaw.detach().cpu().tolist(),'root_speed_xy_m_s':root_state[:,7:9].norm(dim=-1).detach().cpu().tolist(),
        'waypoint':state['waypoint'].detach().cpu().tolist(),'route_node_count':len(waypoints),
        'route_done':state['route_done'].detach().cpu().tolist(),
        'actual_motor35_last4':motor_action[:,-4:].detach().cpu().tolist(),
        'cached_fast_state':{},'pause_reasons':{}}
    for name in ('walk_ready','turn_ready','carry_guard_paused','carry_guard_bad_s','carry_guard_recovery_s','carry_safe_reward','compact'):
        value=fast_state.get(name)
        if isinstance(value,torch.Tensor):out['cached_fast_state'][name]=value.detach().cpu().tolist()
    for name,key,invert in (('initial_handoff_not_ready','walk_ready',True),('object_guard_paused','carry_guard_paused',False)):
        value=fast_state.get(key)
        if isinstance(value,torch.Tensor):out['pause_reasons'][name]=((~value) if invert else value).detach().cpu().tolist()
    if waypoints and isinstance(fast_state.get('turn_ready'),torch.Tensor):
        target=root_state.new_tensor(waypoints)[state['waypoint'],3]
        error=torch.atan2(torch.sin(target-yaw),torch.cos(target-yaw))
        out['waypoint_yaw_error_rad']=error.detach().cpu().tolist()
        out['pause_reasons']['turn_settle_not_ready']=((error.abs()>turn_threshold)&~fast_state['turn_ready']).detach().cpu().tolist()
    out['compact_available_from_cache']='compact' in out['cached_fast_state']
    return out


def upright_tilt_degrees(quaternion):
    """Angle between a body's local +Z and world +Z, for wxyz quaternions."""
    import torch
    return torch.rad2deg(torch.acos((1. - 2. * quaternion[..., 1:3].square().sum(-1)).clamp(-1., 1.)))


class LoadedWalkEvaluationTelemetry:
    """Copy loaded-task diagnostics after physics, before automatic reset."""
    def __init__(self, raw, snapshot):
        import torch
        self.raw, self.manager = raw, raw.termination_manager
        self.mdp = sys.modules.get("single_bottle.loaded_walk_mdp")
        if self.mdp is None or not Path(self.mdp.__file__).resolve().is_relative_to(snapshot.resolve()):
            raise RuntimeError("Loaded-walk telemetry must use the checkpoint's frozen MDP")
        self.terms = list(self.manager.active_terms)
        self.counts = {name: 0 for name in self.terms}
        self.clean_successes = self.success_with_failures = 0
        self.last = {}
        self.last_actor_action = torch.zeros((raw.num_envs, 12), device=raw.device)
        self.torso_id = raw.scene["robot"].find_bodies("torso_link")[0][0]
        self.episode_records = []
        self.completed_per_env = [0] * raw.num_envs
        self.episode_metrics = [self.empty_metrics() for _ in range(raw.num_envs)]
        self.stability_last = {}
        self.payload_last = {}
        self.axis_reference = torch.zeros((raw.num_envs, 3), device=raw.device)
        self.axis_reference_valid = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
        self.root_motion = [{"natural_start_local_xyz": None, "phase4_start_local_xyz": None,
                             "last_local_xyz": None} for _ in range(raw.num_envs)]
        self.original_compute = self.manager.compute
        self.manager.compute = self.capture

    @staticmethod
    def empty_metrics():
        return {"steps": 0, "maximum_phase": 0, "maximum_waypoint": 0,
                "maximum_root_xy_displacement_m": 0., "maximum_phase4_root_xy_displacement_m": 0.,
                "phase4plus_samples": 0, "invalid_stability_samples": 0,
                **{name + suffix: 0. for name in ("base_tilt_deg", "torso_tilt_deg",
                    "base_xy_angular_speed_rad_s", "torso_xy_angular_speed_rad_s",
                    "payload_slip_m", "bottle_world_tilt_deg", "bottle_in_palm_axis_change_deg")
                   for suffix in ("_square_sum", "_peak")}}

    @staticmethod
    def summarize_metrics(metrics):
        count = metrics["phase4plus_samples"]
        return {**{key: (None if key.endswith("_peak") and not count else value)
                   for key, value in metrics.items() if not key.endswith("_square_sum")},
                **{key.removesuffix("_square_sum") + "_rms":
                   (value / count) ** .5 if count else None
                   for key, value in metrics.items() if key.endswith("_square_sum")}}

    def capture_stability(self, done, fired):
        import torch
        r = self.raw.scene["robot"].data
        # Fresh sensor reads only: no MDP update, controller call or physics write.
        payload = self.mdp.right_mdp.measure(self.raw)
        state = self.raw._right_state
        axis_palm = self.mdp.quat_apply(self.mdp.quat_inverse(payload["palm_quat"]), payload["axis_world"])
        reference_new = state["capture_valid"] & ~self.axis_reference_valid & torch.isfinite(axis_palm).all(-1)
        self.axis_reference[reference_new] = axis_palm[reference_new].detach()
        self.axis_reference_valid |= reference_new
        axis_change = torch.rad2deg(torch.acos((axis_palm*self.axis_reference).sum(-1).clamp(-1., 1.)))
        axis_change = torch.where(self.axis_reference_valid, axis_change, torch.full_like(axis_change, float("nan")))
        root_local = (r.root_pos_w-self.raw.scene.env_origins).detach().cpu().tolist()
        torso_q = r.body_quat_w[:, self.torso_id]
        torso_omega = self.mdp.quat_apply(self.mdp.quat_inverse(torso_q),
                                         r.body_link_vel_w[:, self.torso_id, 3:])
        values = {"base_tilt_deg": upright_tilt_degrees(r.root_quat_w),
                  "torso_tilt_deg": upright_tilt_degrees(torso_q),
                  "base_xy_angular_speed_rad_s": r.root_ang_vel_b[:, :2].norm(dim=-1),
                  "torso_xy_angular_speed_rad_s": torso_omega[:, :2].norm(dim=-1),
                  "payload_slip_m": payload["slip"].norm(dim=-1),
                  "bottle_world_tilt_deg": torch.rad2deg(payload["tilt"]),
                  "bottle_in_palm_axis_change_deg": axis_change}
        phases, waypoints = state["phase"].tolist(), state["waypoint"].tolist()
        copied_values = {name: [float(item) if torch.isfinite(item).item() else None for item in value.detach().cpu()]
                         for name, value in values.items()}
        self.stability_last = {**copied_values,
            "root_local_xyz": root_local,
            "base_height_m": (r.root_pos_w[:, 2] - self.raw.scene.env_origins[:, 2]).tolist(),
            "phase": phases, "waypoint": waypoints}
        self.payload_last = {**{name: copied_values[name] for name in (
            "payload_slip_m", "bottle_world_tilt_deg", "bottle_in_palm_axis_change_deg")},
            "slip_palm_xyz_m": payload["slip"].detach().cpu().tolist(),
            "bottle_axis_palm": axis_palm.detach().cpu().tolist(),
            "axis_reference_palm": self.axis_reference.detach().cpu().tolist(),
            "axis_reference_valid": self.axis_reference_valid.detach().cpu().tolist(),
            "digit_normal_N": payload["digit_normal"].detach().cpu().tolist(),
            "grasped": payload["grasped"].detach().cpu().tolist(),
            "root_local_xyz": root_local}
        for index, metrics in enumerate(self.episode_metrics):
            motion = self.root_motion[index]
            if motion["natural_start_local_xyz"] is None:
                motion["natural_start_local_xyz"] = list(root_local[index])
            motion["last_local_xyz"] = list(root_local[index])
            distance = lambda start: sum((root_local[index][j]-start[j])**2 for j in (0, 1))**.5
            metrics["maximum_root_xy_displacement_m"] = max(metrics["maximum_root_xy_displacement_m"],
                                                          distance(motion["natural_start_local_xyz"]))
            metrics["steps"] += 1
            metrics["maximum_phase"] = max(metrics["maximum_phase"], phases[index])
            metrics["maximum_waypoint"] = max(metrics["maximum_waypoint"], waypoints[index])
            if phases[index] >= 4:
                if motion["phase4_start_local_xyz"] is None:
                    motion["phase4_start_local_xyz"] = list(root_local[index])
                metrics["maximum_phase4_root_xy_displacement_m"] = max(
                    metrics["maximum_phase4_root_xy_displacement_m"], distance(motion["phase4_start_local_xyz"]))
                finite = all(torch.isfinite(values[name][index]).item() for name in values)
                if finite:
                    metrics["phase4plus_samples"] += 1
                    for name, array in copied_values.items():
                        value = array[index]
                        metrics[name + "_square_sum"] += value * value
                        metrics[name + "_peak"] = max(metrics[name + "_peak"], value)
                else:
                    metrics["invalid_stability_samples"] += 1
            if bool(done[index]):
                self.completed_per_env[index] += 1
                events = [name for name, value in fired.items() if bool(value[index])]
                self.episode_records.append({"env_index": index, "episode_index": self.completed_per_env[index],
                    "simulated_seconds": metrics["steps"] * self.raw.step_dt,
                    "termination_events": events, "metrics": self.summarize_metrics(metrics),
                    "root_motion": dict(motion),
                    "metric_sums": dict(metrics)})
                self.episode_metrics[index] = self.empty_metrics()
                self.root_motion[index] = {"natural_start_local_xyz": None, "phase4_start_local_xyz": None,
                                           "last_local_xyz": None}
                self.axis_reference_valid[index] = False
                self.axis_reference[index] = 0.

    def stability_summary(self):
        combined = self.empty_metrics()
        for metrics in [record["metric_sums"] for record in self.episode_records] + self.episode_metrics:
            for name, value in metrics.items():
                combined[name] = max(combined[name], value) if name.endswith("_peak") or name.startswith("maximum_") else combined[name] + value
        return {"measurement_timing": "every post-physics control step before automatic reset",
            "phase_gate": "cached task phase >= 4: carry and stop; pickup excluded from stability aggregates",
            "tilt_definition": "local body +Z angle to world +Z, degrees",
            "angular_speed_definition": "norm of body-frame angular velocity X/Y, radians/second",
            "base_body": "articulation root", "torso_body": "torso_link",
            "natural_start": not bool(getattr(self.raw.cfg, "loaded_walk_conditional_reset", False)),
            "completed_episodes": len(self.episode_records),
            "phase4plus_simulated_seconds": combined["phase4plus_samples"] * self.raw.step_dt,
            "aggregate_including_partial_episodes": self.summarize_metrics(combined),
            "completed_episode_records": [{key: value for key, value in record.items() if key != "metric_sums"}
                                          for record in self.episode_records],
            "current": self.stability_last,
            "current_episode_metrics": [self.summarize_metrics(metrics) for metrics in self.episode_metrics],
            "current_episode_root_motion": [dict(motion) for motion in self.root_motion],
            "payload_definitions": {"payload_slip_m": "norm of actual bottle-in-palm displacement from physical capture",
                "bottle_in_palm_axis_change_deg": "axis angle from first post-physics physical capture sample, expressed in palm frame; no assumed hand axis",
                "root_displacement": "maximum actual XY displacement from first natural-episode sample or first phase4 sample; not integrated commanded speed"},
            "scope": "Read-only physical measurements; no causal or full-delivery claim"}

    def capture(self):
        import torch
        done = self.original_compute()
        fired = {name: self.manager.get_term(name).clone() for name in self.terms}
        failure = torch.zeros_like(done)
        for name, value in fired.items():
            self.counts[name] += int(value.sum())
            if name != "success" and not self.manager.get_term_cfg(name).time_out:
                failure |= value
        success = fired.get("success", torch.zeros_like(done))
        self.clean_successes += int((success & ~failure).sum())
        self.success_with_failures += int((success & failure).sum())
        self.last_actor_action = self.raw._loaded_walk_last_policy_action.detach().clone()
        def copied(value):
            if isinstance(value, torch.Tensor):
                return value.detach().clone().cpu().tolist()
            if isinstance(value, dict):
                return {key: copied(item) for key, item in value.items()}
            return value
        self.last = copied(self.mdp.diagnostic_state(self.raw))
        self.capture_stability(done, fired)
        return done

    def sample(self):
        return {"physical_state_timing": "post_physics_before_automatic_reset",
                "loaded_walk_diagnostics": self.last, "termination_counts": dict(self.counts),
                "payload_state": self.payload_last,
                "success_count": self.clean_successes, "physical_stability": self.stability_summary()}

    def summary(self):
        return {**self.sample(), "raw_success_count": self.counts.get("success", 0),
                "success_with_failure_count": self.success_with_failures,
                "full_delivery_success_count": 0, "success_scope": self.raw.cfg.task_scope,
                "telemetry_scope": "Read-only cached loaded-walk diagnostic extraction before reset"}

    def close(self):
        self.manager.compute = self.original_compute


class PhysicalEvaluationTelemetry:
    """Observe real termination/state tensors before Isaac's automatic reset."""

    def __init__(self, raw, snapshot: Path):
        import torch

        self.torch = torch
        self.raw = raw
        self.mdp = sys.modules.get("dual_bottle.mdp")
        if self.mdp is None or not Path(self.mdp.__file__).resolve().is_relative_to(snapshot.resolve()):
            raise RuntimeError("Evaluation metrics must use the checkpoint's already loaded MDP source.")
        self.grasp_flags = self.mdp.reward_helpers.assigned_bottle_grasp_flags
        helper = sys.modules[self.grasp_flags.__module__]
        if not Path(helper.__file__).resolve().is_relative_to(snapshot.resolve()):
            raise RuntimeError("Grasp metrics did not resolve to the checkpoint's source snapshot.")
        self.manager = raw.termination_manager
        self.terms = list(self.manager.active_terms)
        self.counts = torch.zeros(len(self.terms), dtype=torch.long, device=raw.device)
        self.failure_indices = [index for index, name in enumerate(self.terms)
                                if name != "success" and not self.manager.get_term_cfg(name).time_out]
        self.success_index = self.terms.index("success") if "success" in self.terms else None
        self.clean_successes = torch.zeros((), dtype=torch.long, device=raw.device)
        self.success_with_failures = torch.zeros_like(self.clean_successes)
        self.mdp_success_events = torch.zeros(raw.num_envs, dtype=torch.long, device=raw.device)
        self.previous_mdp_success = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
        self.maximum_lift = torch.zeros(raw.num_envs, 2, device=raw.device)
        self.maximum_dual_lift = torch.zeros(raw.num_envs, device=raw.device)
        self.maximum_grasped_dual_lift = torch.zeros_like(self.maximum_dual_lift)
        self.maximum_phase = torch.zeros(raw.num_envs, dtype=torch.long, device=raw.device)
        self.rest_height = float(raw.cfg.bottle_rest_z)
        self.last = {}
        self.maximum_waypoint=torch.zeros(raw.num_envs,dtype=torch.long,device=raw.device)
        self.navigation_last={}
        self.original_compute = self.manager.compute
        self.manager.compute = self.capture

    def capture(self):
        result = self.original_compute()
        torch = self.torch
        fired = torch.stack([self.manager.get_term(name) for name in self.terms], dim=-1)
        self.counts.add_(fired.sum(dim=0))
        failure = fired[:, self.failure_indices].any(dim=-1)
        if self.success_index is not None:
            success = fired[:, self.success_index]
            self.clean_successes.add_((success & ~failure).sum())
            self.success_with_failures.add_((success & failure).sum())
        robot, pos, _quat, _lin, _ang, _grasp, forces, _goals = self.mdp.tensors(self.raw)
        flags = self.grasp_flags(forces)
        state = self.mdp._state(self.raw)
        self.maximum_waypoint.copy_(torch.maximum(self.maximum_waypoint,state['waypoint']))
        self.navigation_last=evaluation_navigation_values(robot.data.root_state_w,self.raw.scene.env_origins,state,
            getattr(self.raw,'_fast_state',{}),self.raw.action_manager.action,getattr(self.raw.cfg,'route_waypoints',()),
            getattr(self.raw.cfg,'fast_navigation_turn_threshold_rad',.30))
        self.last_actor_action=getattr(self.raw,'_fast_last_policy_action',self.raw.action_manager.action).clone()
        phase = state["phase"]
        mdp_success = state["success"]
        self.mdp_success_events.add_((mdp_success & ~self.previous_mdp_success & ~failure).long())
        self.previous_mdp_success.copy_(torch.where(result, torch.zeros_like(mdp_success), mdp_success))
        height = pos[..., 2] - self.raw.scene.env_origins[:, 2, None]
        lift = height - self.rest_height
        dual_lift = lift.min(dim=-1).values
        self.maximum_lift.copy_(torch.maximum(self.maximum_lift, lift))
        self.maximum_dual_lift.copy_(torch.maximum(self.maximum_dual_lift, dual_lift))
        held_lift = torch.where(flags.all(dim=-1), dual_lift, torch.zeros_like(dual_lift))
        self.maximum_grasped_dual_lift.copy_(torch.maximum(self.maximum_grasped_dual_lift, held_lift))
        self.maximum_phase.copy_(torch.maximum(self.maximum_phase, phase))
        # Clone tensors that reset hooks subsequently overwrite in-place.
        self.last = {"height": height.clone(), "lift": lift.clone(), "grasp_flags": flags.clone(),
                     "phase": phase.clone(), "mdp_success": mdp_success.clone(), "termination_events": fired,
                     "pelvis_height": (robot.data.root_pos_w[:, 2] - self.raw.scene.env_origins[:, 2]).clone()}
        return result

    def term_counts(self) -> dict:
        return dict(zip(self.terms, map(int, self.counts.cpu().tolist())))

    def sample(self) -> dict:
        return {**self.navigation_last,"physical_state_timing": "post_physics_before_automatic_reset",
                "bottle_height_above_ground_m": self.last["height"].cpu().tolist(),
                "bottle_lift_m": self.last["lift"].cpu().tolist(),
                "grasp_flags": self.last["grasp_flags"].cpu().tolist(),
                "phase": self.last["phase"].cpu().tolist(),
                "mdp_success": self.last["mdp_success"].cpu().tolist(),
                "pelvis_height_min_m": float(self.last["pelvis_height"].min().item()),
                "termination_events_this_step": dict(zip(self.terms, map(int, self.last["termination_events"].sum(0).cpu().tolist()))),
                "termination_counts": self.term_counts(), "success_count": int(self.clean_successes.item()),
                "mdp_success_event_count": int(self.mdp_success_events.sum().item())}

    def summary(self) -> dict:
        counts = self.term_counts()
        clean_successes = int(self.clean_successes.item())
        full_task = (getattr(self.raw.cfg, "stage", None) == 4
                     and self.raw.cfg.task_final_phase == 5
                     and not hasattr(self.raw.cfg, "skill_name"))
        return {"termination_counts": counts, "raw_success_count": counts.get("success", 0),
                "success_count": clean_successes, "success_with_failure_count": int(self.success_with_failures.item()),
                "mdp_success_event_count": int(self.mdp_success_events.sum().item()),
                "mdp_success_events_per_env": self.mdp_success_events.cpu().tolist(),
                "mdp_success_environment_count": int((self.mdp_success_events > 0).sum().item()),
                "mdp_success_counter_semantics": "Rising edges of the frozen MDP success predicate, excluding simultaneous failure; also observed when the success termination term is disabled.",
                "full_delivery_success_count": clean_successes if full_task else 0,
                "success_scope": self.raw.cfg.task_scope,
                "termination_count_semantics": "Per-term true environment-step events before automatic reset; terms can co-occur. success_count excludes simultaneous failure terms.",
                "physical_state_timing": "post_physics_before_automatic_reset",
                "height_ground_reference": "scene.env_origins[:,2]",
                "lift_reference_bottle_center_height_m": self.rest_height,
                "maximum_bottle_lift_m": self.maximum_lift.max(dim=0).values.cpu().tolist(),
                "maximum_bottle_lift_m_per_env": self.maximum_lift.cpu().tolist(),
                "maximum_dual_bottle_lift_m": float(self.maximum_dual_lift.max().item()),
                "maximum_dual_bottle_lift_m_per_env": self.maximum_dual_lift.cpu().tolist(),
                "maximum_grasped_dual_bottle_lift_m": float(self.maximum_grasped_dual_lift.max().item()),
                "maximum_grasped_dual_bottle_lift_m_per_env": self.maximum_grasped_dual_lift.cpu().tolist(),
                "maximum_phase_per_env": self.maximum_phase.cpu().tolist(),
                "maximum_waypoint_per_env":self.maximum_waypoint.cpu().tolist(),
                "last_navigation_state":self.navigation_last,
                "telemetry_scope":"evaluation-only cached-state extraction; no observation/history/controller tick updates",
                "metrics_mdp_source": str(Path(self.mdp.__file__).resolve())}

    def close(self):
        self.manager.compute = self.original_compute


def play(args, simulation_app, checkpoint_report) -> None:
    output_dir = args.output_dir or TRAINING_DIR / "logs" / "play" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    output_dir = output_dir.expanduser().resolve()
    args.output_dir = output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = output_dir / "source"
    if snapshot.exists():
        raise FileExistsError(f"Use a new output directory to preserve its source snapshot: {output_dir}")
    shutil.copytree(args.checkpoint.parent / "source", snapshot)
    write_report(output_dir / "play_report.json", {"status": "initializing", "checkpoint": str(args.checkpoint),
                                                  "source_snapshot": str(snapshot)})
    # All task and manipulation imports resolve to the checkpoint's immutable
    # copy, while saved YAML below restores absolute robot/policy asset paths.
    sys.path.insert(0, str(snapshot))
    for package in ("dual_bottle", "single_bottle", "manipulation"):
        if any(name == package or name.startswith(package + ".") for name in sys.modules):
            raise RuntimeError(f"{package} was imported before checkpoint snapshot selection.")
    saved_manifest = json.loads((snapshot / "manifest.json").read_text())
    args.frozen_input_snapshot = snapshot
    if saved_manifest["grasp_seed"]:
        os.environ["SAFEROBOT_GRASP_SEED"] = str(snapshot / saved_manifest["grasp_seed"]["snapshot_path"])
    if saved_manifest.get("rsi_reference"):
        os.environ["SAFEROBOT_RSI_REFERENCE"] = str(snapshot / saved_manifest["rsi_reference"]["snapshot_path"])
    if saved_manifest.get("motion_reference"):
        os.environ["SAFEROBOT_MOTION_REFERENCE"] = str(snapshot / saved_manifest["motion_reference"]["snapshot_path"])
    if saved_manifest.get("office_assets"):
        os.environ["SAFEROBOT_RSI_ROOM"] = str(snapshot / saved_manifest["office_assets"]["entry"])
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner
    from agile.rl_env.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.io import dump_yaml

    env_cfg, agent_cfg, saved_mapping = load_checkpoint_configs(args)
    diagnostic_override=bool(getattr(args,'diagnostic_zero_navigation_residual',False))
    if diagnostic_override and (getattr(env_cfg,'skill_name',None)!='carry' or getattr(env_cfg,'fast_policy_action_dim',None)!=12):
        raise ValueError('--diagnostic_zero_navigation_residual requires FastCarry action12')
    if args.camera_eye is not None:
        env_cfg.viewer.eye = tuple(args.camera_eye)
    if args.camera_lookat is not None:
        env_cfg.viewer.lookat = tuple(args.camera_lookat)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    curriculum_evaluation = None
    if getattr(env_cfg, "loaded_walk_curriculum_enabled", False) or getattr(args, "loaded_walk_curriculum_level", None) is not None:
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        curriculum_evaluation = configure_loaded_walk_evaluation_curriculum(
            env_cfg, checkpoint_data, getattr(args, "loaded_walk_curriculum_level", None))
        del checkpoint_data
    report_path = output_dir / "play_report.json"
    report = runtime_report(args, "play", snapshot)
    report.update(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint), task=args.task,
                  stage=getattr(env_cfg, "stage", args.stage), output_dir=str(output_dir),
                  task_scope=getattr(env_cfg, "task_scope", None), task_final_phase=getattr(env_cfg, "task_final_phase", None),
                  video_source="Isaac environment rgb_array render" if args.video else None)
    report.update(effective_seed=env_cfg.seed, checkpoint_training_report=str(checkpoint.parent / "run_report.json"),
                  checkpoint_training_status=checkpoint_report["status"], mapping_verified=True,
                  executed_play_entry=str(Path(__file__).resolve()), executed_play_entry_sha256=sha256(Path(__file__).resolve()))
    if curriculum_evaluation is not None:
        report["loaded_walk_curriculum_evaluation"] = curriculum_evaluation
    report.update(diagnostic_override=diagnostic_override,
        diagnostic_override_details={'actor_indices_zeroed':[8,9,10],'other_dimensions_preserved':True,
            'scope':'single-factor navigation-residual ablation; not an unmodified-policy evaluation'} if diagnostic_override else None,
        frozen_play_entry_sha256=sha256(snapshot/'play_task.py'),evaluation_instrumentation_only=True)
    from policy_vec_wrapper import is_loaded_walk_config
    if is_loaded_walk_config(env_cfg):
        report.update(task_family="right_loaded_walk", learned_lower_residual=True,
                      frozen_upper_source=env_cfg.loaded_walk_upper_source,
                      frozen_upper_checkpoint=env_cfg.frozen_upper_checkpoint if env_cfg.loaded_walk_upper_source == "frozen_pick_policy" else None,
                      frozen_upper_checkpoint_sha256=env_cfg.frozen_upper_checkpoint_sha256 if env_cfg.loaded_walk_upper_source == "frozen_pick_policy" else None,
                      upper_policy_optimized=False)
    write_report(output_dir / "verified_checkpoint_mapping.json", json.loads(canonical_config_json(saved_mapping)))
    write_report(report_path, report)
    dump_yaml(str(output_dir / "env.yaml"), env_cfg)
    env = None
    telemetry = None
    cutaway = None
    native_frame_capture = None
    action_domain = None
    started = time.monotonic()
    step = 0
    episode_ends = 0
    reward_total = 0.0
    samples = []
    try:
        env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
        if args.visual_cutaway:
            from tracking_visualization.video import RenderCutaway
            cutaway = RenderCutaway(env.unwrapped)
            report["render_cutaway"] = cutaway.metadata
            write_report(report_path, report)
        if args.hardware_bounds or hasattr(env.unwrapped, "rsi_hardware_domain"):
            env, action_domain = wrap_hardware_action_domain(env, checkpoint_report)
            report.update(action_domain.summary(), control_domain_override=not checkpoint_report.get("hardware_bounds_enabled", False))
            write_report(output_dir / "hardware_action_domain.json", action_domain.domain)
        if args.video:
            env = gym.wrappers.RecordVideo(
                env, video_folder=str(output_dir / "video"), name_prefix="dual-bottle-isaac",
                step_trigger=lambda step: step == 0,
                video_length=min(args.video_length or args.num_steps, args.num_steps), disable_logger=True,
            )
        from policy_vec_wrapper import make_policy_vec_env
        env = make_policy_vec_env(env, clip_actions=agent_cfg.clip_actions)
        from policy_vec_wrapper import validate_policy_network_dimensions
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        normalizer = data.get("obs_norm_state_dict") if agent_cfg.empirical_normalization else None
        validate_policy_network_dimensions(data["model_state_dict"], env.num_obs, env.num_actions, normalizer)
        del data
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(str(checkpoint), load_optimizer=False)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        obs, _ = env.get_observations()
        telemetry = (LoadedWalkEvaluationTelemetry(env.unwrapped, snapshot) if is_loaded_walk_config(env_cfg)
                     else PhysicalEvaluationTelemetry(env.unwrapped, snapshot))
        if getattr(env.unwrapped, "frozen_upper_policy", None) is not None:
            report["frozen_upper_provider"] = env.unwrapped.frozen_upper_policy.summary()
        report.update(status="playing", num_envs=env.num_envs, control_dt=env.unwrapped.step_dt,
                      observation_dimension=env.num_obs, action_dimension=env.num_actions)
        write_report(report_path, report)
        print("PLAY_RUN", json.dumps({"output_dir": str(output_dir), "checkpoint": str(checkpoint), "stage": report["stage"]}), flush=True)
        with torch.inference_mode():
            while simulation_app.is_running() and step < args.num_steps:
                tick = time.monotonic()
                sampled = step == 0 or (step + 1) % args.info_interval == 0 or step + 1 == args.num_steps
                input_diagnostic = normalized_observation_diagnostic(runner, obs) if sampled else None
                original_action = policy(obs)
                action = diagnostic_policy_action(original_action,diagnostic_override)
                if not torch.isfinite(action).all():
                    report["last_inference_diagnostic"] = input_diagnostic or normalized_observation_diagnostic(runner, obs)
                    raise RuntimeError("Non-finite raw policy action rejected before env.step.")
                if step == 0:
                    report["first_policy_step"] = {"raw_observation": obs.cpu().tolist(),
                                                   "raw_policy_action": action.cpu().tolist(), **input_diagnostic}
                obs, reward, dones, infos = env.step(action)
                if step == 0:
                    # Loaded-task telemetry copies the actor12 command before automatic reset.
                    if is_loaded_walk_config(env.unwrapped.cfg):
                        applied = telemetry.last_actor_action
                    else:
                        applied = action_domain.last_applied if action_domain is not None else action
                    report["first_policy_step"]["applied_action"] = applied.cpu().tolist()
                    write_report(report_path, report)
                runner.alg.policy.reset(dones)
                step += 1
                if args.native_frame and step == min(50, args.num_steps):
                    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
                    args.native_frame.parent.mkdir(parents=True, exist_ok=True)
                    viewport = get_active_viewport()
                    if viewport is None:
                        raise RuntimeError("--native_frame requires an active native viewport")
                    native_frame_capture = capture_viewport_to_file(viewport, str(args.native_frame))
                    report["native_frame"] = {"path": str(args.native_frame), "scheduled_after_real_step": step}
                    write_report(report_path, report)
                episode_ends += int(dones.sum().item())
                mean_reward = float(reward.mean().item())
                reward_total += mean_reward
                if not torch.isfinite(action).all() or not torch.isfinite(reward).all():
                    raise RuntimeError("Non-finite policy actions or environment rewards.")
                if step == 1 or step % args.info_interval == 0 or step == args.num_steps:
                    sample = {"step": step, "simulated_seconds": step * env.unwrapped.step_dt,
                              "reward_mean": mean_reward, "episode_ends": episode_ends}
                    sample.update(telemetry.sample())
                    sample.update(input_diagnostic)
                    sample["raw_policy_action_absolute_max"] = float(action.abs().max().item())
                    sample['diagnostic_override']=diagnostic_override
                    if action.shape[1]==12:
                        sample['original_actor_action12']=original_action.cpu().tolist()
                        sample['issued_actor_action12']=action.cpu().tolist()
                        sample['actual_actor_action12']=telemetry.last_actor_action.cpu().tolist()
                    sample["reset_environment_ids"] = dones.nonzero(as_tuple=False).flatten().cpu().tolist()
                    samples.append(sample)
                    print("PLAY_STEP", json.dumps(sample), flush=True)
                if args.real_time:
                    time.sleep(max(0.0, env.unwrapped.step_dt - (time.monotonic() - tick)))
        report.update(status="completed" if step == args.num_steps else "stopped", steps=step,
                      simulated_seconds=step * env.unwrapped.step_dt, episode_ends=episode_ends,
                      mean_reward=reward_total / max(step, 1))
    except BaseException as error:
        report.update(status="failed", exception=repr(error), steps=step)
        raise
    finally:
        if telemetry is not None:
            report.update(telemetry.summary())
            telemetry.close()
        if action_domain is not None:
            report.update(action_domain.summary())
        if cutaway is not None:
            cutaway.close()
        if env is not None:
            env.close()  # RecordVideo flushes the actual rendered frames here.
        report.update(wall_seconds=time.monotonic() - started, samples=samples,
                      videos=[str(path) for path in sorted((output_dir / "video").glob("*.mp4"))])
        write_report(report_path, report)


def main() -> None:
    configure_local_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", help="Defaults to the checkpoint's registered task; a different task is rejected.")
    parser.add_argument("--checkpoint", type=Path, help="A trained local PPO checkpoint (required).")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--stage", type=int)
    parser.add_argument("--loaded_walk_curriculum_level", type=int, choices=(0, 1, 2), default=None,
                        help="Fix loaded-walk evaluation difficulty; default infers only unanimous saved curriculum levels and rejects mixed/missing levels.")
    parser.add_argument("--seed", type=int, help="Override the saved random seed; default restores checkpoint seed.")
    parser.add_argument("--num_steps", "--steps", type=int, default=3000)
    parser.add_argument("--info_interval", type=int, default=50)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--visual_cutaway", action="store_true",
                        help="Hide ceiling/luminaire visual meshes for native PLAY; physics is unchanged")
    parser.add_argument("--native_frame", type=Path,
                        help="Save one native viewport screenshot after 50 actual PLAY steps")
    parser.add_argument("--video_length", type=int, help="Rendered control steps to record; defaults to all --num_steps.")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--camera_eye", nargs=3, type=float)
    parser.add_argument("--camera_lookat", nargs=3, type=float)
    parser.add_argument("--real_time", action="store_true")
    parser.add_argument('--diagnostic_zero_navigation_residual',action='store_true',help='Evaluation-only FastCarry12 ablation: zero actor residual indices8:11, preserve arms/grip/height')
    parser.add_argument("--hardware_bounds", action="store_true", help="Explicitly bound upper motor commands by actual hard-q/affine limits and lower commands to [-1,1]; inherited from bounded checkpoints.")
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.native_frame and args.headless:
        parser.error("--native_frame requires native GUI playback without --headless")
    if min(args.num_envs, args.num_steps, args.info_interval) < 1 or (args.video_length is not None and args.video_length < 1):
        parser.error("Environment count, step count, info interval, and video length must be positive.")
    if args.checkpoint is None:
        parser.error("--checkpoint is required")
    if not args.checkpoint.expanduser().is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    try:
        checkpoint_report = prepare_checkpoint(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    if args.video:
        args.enable_cameras = True
    launcher = AppLauncher(args)
    try:
        play(args, launcher.app, checkpoint_report)
    except BaseException as error:
        details = traceback.format_exc()
        print("PLAY_FAILED", details, flush=True)
        if args.output_dir:
            path = args.output_dir / "play_report.json"
            report = json.loads(path.read_text()) if path.exists() else {}
            report.update(status="failed", exception=repr(error), traceback=details)
            write_report(path, report)
        launcher.app.app.post_quit(1)
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
