#!/usr/bin/env python3
"""Warm-start the AGILE v1.2 PPO actor from eligible real Isaac demonstrations.

This is offline behavior cloning, not a physics rollout. Failed traces are
rejected before Torch is imported. A saved checkpoint has an untrained critic
and a fresh PPO optimizer, and still requires closed-loop Isaac evaluation.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

from train_task import TRAINING_DIR, configure_local_logging, runtime_report, sha256, write_report
from play_task import canonical_config_json, load_saved_yaml


def mapping_sha256(value) -> str:
    return hashlib.sha256(canonical_config_json(value).encode()).hexdigest()


def validate_motor_targets(trace, report, env_cfg, actions) -> dict:
    """Check real affine/clip semantics; upper raw actions are not normalized."""
    import numpy as np

    names = report["upper_joint_order"]
    if len(names) != 31 or len(set(names)) != 31:
        raise ValueError("Expected the 31 actual upper motor joint names.")

    def resolve(value, default):
        result = np.full(31, default, dtype=np.float64)
        if isinstance(value, (float, int)):
            result[:] = value
        else:
            for index, name in enumerate(names):
                matches = [item for pattern, item in value.items() if re.fullmatch(pattern, name)]
                if len(matches) > 1:
                    raise ValueError(f"Ambiguous action configuration for {name}")
                if matches:
                    result[index] = matches[0]
        return result

    cfg = env_cfg["actions"]["upper_body_joint_pos"]
    scale = np.broadcast_to(np.asarray(report["action_scale"], dtype=np.float64).reshape(-1), (31,))
    offset = np.broadcast_to(np.asarray(report["action_offset"], dtype=np.float64).reshape(-1), (31,))
    if not np.allclose(scale, resolve(cfg["scale"], 1.), atol=1e-6, rtol=1e-6):
        raise ValueError("Actual upper motor scale differs from the saved action configuration.")
    if not cfg["use_default_offset"] and not np.allclose(offset, resolve(cfg["offset"], 0.), atol=1e-6, rtol=1e-6):
        raise ValueError("Actual upper motor offset differs from the saved action configuration.")
    cursor = 0
    slices = {}
    for name in report["action_term_order"]:
        dimension = {"upper_body_joint_pos": 31, "lower_body_joint_pos": 4}[name]
        slices[name] = slice(cursor, cursor + dimension)
        cursor += dimension
    if cursor != 35 or list(env_cfg["actions"]) != report["action_term_order"]:
        raise ValueError("Actual action term ordering differs from the saved configuration.")
    processed = actions[..., slices["upper_body_joint_pos"]] * scale + offset
    if cfg["clip"] is not None:
        lower, upper = np.full(31, -np.inf), np.full(31, np.inf)
        for pattern, bounds in cfg["clip"].items():
            for index, name in enumerate(names):
                if re.fullmatch(pattern, name):
                    lower[index], upper[index] = bounds
        processed = np.clip(processed, lower, upper)
    recorded = np.asarray(trace["upper_target"]).reshape(processed.shape)
    if not np.allclose(processed, recorded, atol=2e-5, rtol=1e-5):
        raise ValueError("Pre-action raw inputs do not reproduce the recorded upper motor targets.")
    hard = np.asarray(report["upper_joint_hard_limits"], dtype=float).reshape(31, 2)
    soft = np.asarray(report["upper_joint_soft_limits"], dtype=float).reshape(31, 2)
    if ((processed < hard[:, 0] - 1e-4) | (processed > hard[:, 1] + 1e-4)).any():
        raise ValueError("Processed upper motor targets exceed actual physical joint hard limits.")
    torques = np.asarray(trace["applied_torque"])
    limits = np.asarray(report["joint_effort_limits"], dtype=float).reshape(-1)
    if torques.shape[-1] != len(report["joint_names"]) or limits.shape[-1] != torques.shape[-1]:
        raise ValueError("Recorded torques and actual simulated effort limits have different joint order widths.")
    if not np.isfinite(torques).all() or not np.isfinite(limits).all() or (limits <= 0).any():
        raise ValueError("Non-finite torque evidence or invalid physical effort limits.")
    if (np.abs(torques) > limits * 1.001 + 1e-3).any():
        raise ValueError("Recorded actuator torques exceed the actual simulated effort limits.")
    return {"upper_target_hard_limits_passed": True,
            "upper_target_soft_limit_exceedance_values": int(((processed < soft[:, 0]) | (processed > soft[:, 1])).sum()),
            "soft_limit_semantics": "Training soft constraint; physical hard limits and configured motor clip remain authoritative.",
            "actuator_effort_limits_passed": True,
            "upper_raw_absolute_max": float(np.abs(actions[..., slices["upper_body_joint_pos"]]).max()),
            "lower_raw_clamped_values": int((np.abs(actions[..., slices["lower_body_joint_pos"]]) > 1).sum())}


def artifact_path(report_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else report_path.parent / path).resolve(strict=True)


def validate_demonstration_scope(report_path, report, env_cfg, trace, control_dt) -> dict:
    """Require a predeclared curriculum endpoint and its real terminal hold."""
    import numpy as np

    if report.get("schema_version", 0) < 3:
        raise ValueError("Eligible demonstrations require schema 3 with a predeclared rollout plan.")
    contracts = {"stage0_grasp_lift": {"stages": (0,), "last": "lift", "final_phase": 2},
                 "standing_pick_place": {"stages": (0, 3), "last": "retreat", "final_phase": 5}}
    scope = report.get("demonstration_scope")
    if scope == "full_delivery":
        raise ValueError("full_delivery needs a separate validated full-route collector; standing traces cannot declare it.")
    if scope not in contracts:
        raise ValueError(f"Unsupported declared demonstration scope: {scope}")
    contract = contracts[scope]
    if report.get("full_delivery_success") is not False:
        raise ValueError("This collector's grasp/lift or standing scope must keep full_delivery_success=false.")
    if env_cfg["stage"] not in contract["stages"] or env_cfg["task_final_phase"] != contract["final_phase"]:
        raise ValueError(f"{scope} is incompatible with the saved curriculum stage/final phase.")
    plan_path = artifact_path(report_path, report["rollout_plan_file"])
    if sha256(plan_path) != report["rollout_plan_sha256"]:
        raise ValueError("Demonstration's predeclared rollout plan SHA mismatch.")
    plan = json.loads(plan_path.read_text())
    termination_rule = plan.get("termination_rule", "planned_duration")
    if termination_rule not in ("planned_duration", "on_task_success"):
        raise ValueError("Unknown predeclared rollout termination rule.")
    if termination_rule == "on_task_success" and (scope != "stage0_grasp_lift" or report.get("runtime_success_triggered") is not True):
        raise ValueError("Natural task-success termination requires a genuinely triggered stage-0 collector.")
    if termination_rule == "on_task_success":
        condition = plan["success_condition"]
        if report.get("runtime_training_mdp_success") is not True:
            raise ValueError("Collector did not confirm the frozen task's real MDP success predicate.")
        for name in ("assigned_bottle_opposing_contacts_both", "both_bottles_without_table_support", "training_mdp_success_required"):
            if condition.get(name) is not True:
                raise ValueError(f"Predeclared task-success condition is missing: {name}")
        if condition["minimum_lift_above_training_rest_z_m"] < .10 or condition["minimum_bottle_up_cos"] < .94 or condition["continuous_duration_s"] < .5:
            raise ValueError("Predeclared natural success weakens the stage-0 physical criterion.")
        triggered = np.asarray(trace["runtime_success_triggered"]).astype(bool).reshape(-1)
        if np.flatnonzero(triggered).tolist() != [len(triggered) - 1]:
            raise ValueError("The real trace must end on its first declared runtime success trigger.")
        if int(report["runtime_success_step"]) != int(np.asarray(trace["step"]).reshape(-1)[-1]):
            raise ValueError("Runtime success step does not identify the final physical trace sample.")
    expected = {"demonstration_scope": scope, "requested_stop_after": contract["last"],
                "training_stage": env_cfg["stage"], "task_final_phase": contract["final_phase"]}
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError(f"Predeclared rollout plan disagrees with scope/environment field {key}.")
    if report.get("requested_stop_after") != contract["last"] or report.get("execution_stopped_as_planned") is not True:
        raise ValueError("The rollout did not successfully finish its originally requested endpoint.")
    planned = plan["planned_phases"]
    if not planned or planned[-1] != contract["last"] or report.get("completed_phases") != planned:
        raise ValueError("Every predeclared phase must complete in order; post-failure trace prefixes are not experts.")
    phases = np.asarray(trace["phase"]).astype(str).reshape(-1)
    actual = []
    for phase in phases:
        if phase != "settle" and (not actual or actual[-1] != phase):
            actual.append(phase)
    if actual != planned or phases[-1] != contract["last"]:
        raise ValueError("Trace contains missing/extra phases or continues past its declared endpoint.")
    audit = {"demonstration_scope": scope, "planned_endpoint_verified": True,
             "training_stage": env_cfg["stage"], "full_delivery_success": False,
             "rollout_plan": str(plan_path), "rollout_plan_sha256": report["rollout_plan_sha256"],
             "termination_rule": termination_rule}
    if scope == "stage0_grasp_lift":
        minimum_lift = float(plan["minimum_lift_m"])
        minimum_hold = float(plan["minimum_hold_s"])
        if minimum_lift < .10 or minimum_hold < .5:
            raise ValueError("Stage 0 scope cannot weaken the task's 10 cm / 0.5 s success criterion.")
        count = int(np.ceil(minimum_hold / control_dt - 1e-8))
        if len(phases) < count or not (phases[-count:] == "lift").all():
            raise ValueError("Trace has no complete terminal lift-hold window.")
        if termination_rule == "planned_duration" and not np.asarray(trace["holding"])[-count:].astype(bool).all():
            raise ValueError("The terminal lift hold was not executed as planned.")
        if termination_rule == "on_task_success":
            condition = np.asarray(trace["runtime_task_condition"]).astype(bool).reshape(-1)
            stable = np.asarray(trace["runtime_task_success_stable_s"]).reshape(-1)
            if not condition[-count:].all() or stable[-1] < minimum_hold - 1e-6:
                raise ValueError("The runtime success trigger lacks its complete real physical success window.")
        if report["num_envs"] != 1:
            raise ValueError("The schema 3 standing collector currently validates one physical environment at a time.")
        pose = np.asarray(trace["bottle_pose_w"])[-count:].reshape(count, 2, 7)
        grasped = np.asarray(trace["grasp_flags"])[-count:].reshape(count, 2).astype(bool)
        supported = np.asarray(trace["table_support"])[-count:].reshape(count, 2).astype(bool)
        baseline = np.asarray(report["settled_bottle_positions_w"])[..., 2].reshape(2)
        baseline = np.maximum(baseline, float(env_cfg["bottle_rest_z"]))
        if not np.isfinite(pose).all() or not np.isfinite(baseline).all():
            raise ValueError("Terminal bottle pose or lift reference contains non-finite values.")
        lift = pose[..., 2] - baseline
        upright = 1 - 2 * (pose[..., 4] ** 2 + pose[..., 5] ** 2)
        if not grasped.all() or supported.any() or (lift < minimum_lift - 1e-4).any() or (upright < .94).any():
            raise ValueError("Terminal samples do not show both bottles genuinely grasped, lifted, upright and unsupported.")
        thresholds = report["scope_thresholds"]
        maximum_tilt = float(thresholds["base_fall_tilt_deg"])
        minimum_base_height = float(thresholds["minimum_base_height_m"])
        forbidden_contact = float(thresholds["forbidden_table_contact_n"])
        allowed_contact_names = thresholds["allowed_table_contact_names_contain"]
        if maximum_tilt > 55 or minimum_base_height < .45 or forbidden_contact > 40:
            raise ValueError("Reported physical thresholds weaken the saved task's failure constraints.")
        if set(allowed_contact_names) != {"hand", "ankle"}:
            raise ValueError("Unexpected body exemptions in the physical table-contact checks.")
        base_height = np.asarray(trace["root_state_w"])[-count:, 2]
        base_tilt = np.asarray(trace["base_tilt_deg"])[-count:]
        if not np.isfinite(base_height).all() or not np.isfinite(base_tilt).all():
            raise ValueError("Terminal free-base measurements contain non-finite values.")
        if (base_height < minimum_base_height).any() or (base_tilt > maximum_tilt).any():
            raise ValueError("The terminal lift hold did not preserve free-base stability.")
        table_force = np.linalg.norm(np.asarray(trace["robot_table_forces_w"])[-count:].reshape(count, -1, 3), axis=-1)
        if not np.isfinite(table_force).all():
            raise ValueError("Terminal robot/table force evidence contains non-finite values.")
        body_names = report["robot_table_contact_body_order"]
        if table_force.shape[1] != len(body_names):
            raise ValueError("Robot/table force width does not match its physical body ordering.")
        forbidden_indices = [index for index, name in enumerate(body_names)
                             if not any(allowed in name for allowed in allowed_contact_names)]
        maximum_forbidden_force = float(table_force[:, forbidden_indices].max())
        if maximum_forbidden_force > forbidden_contact:
            raise ValueError("Forbidden robot/table contact persists during the terminal free-base lift hold.")
        audit.update(terminal_hold_seconds=count * control_dt, minimum_bottle_lift_m=lift.min(0).tolist(),
                     maximum_terminal_base_tilt_deg=float(base_tilt.max()),
                     maximum_terminal_robot_table_force_n=float(table_force.max()),
                     maximum_terminal_forbidden_robot_table_force_n=maximum_forbidden_force,
                     physical_thresholds=thresholds)
    return audit


def validate_demonstration(report_path: Path, target_env: Path | None = None) -> dict:
    """Validate eligibility and the exact data/configuration provenance."""
    report_path = report_path.expanduser().resolve(strict=True)
    report = json.loads(report_path.read_text())
    if report.get("demonstration_eligible") is not True:
        raise ValueError("Demonstration rejected: physical validator did not set demonstration_eligible=true.")
    if report.get("status") != "completed" or report.get("errors"):
        raise ValueError("Demonstration rejected: validator failed, stopped, or recorded errors.")
    if report.get("observation_timing") != "pre_action":
        raise ValueError("Demonstration requires explicitly paired pre_action policy_observation and action.")
    for name in ("root_pose_writes", "bottle_pose_writes", "grasp_attachments", "external_root_forces"):
        if report.get("intervention", {}).get(name) is not False:
            raise ValueError(f"Demonstration rejected: physical intervention flag {name} is not false.")

    paths = {name: artifact_path(report_path, report[key]) for name, key in (
        ("trace", "trace_file"), ("env", "env_config_file"), ("agent", "agent_config_file"),
        ("source", "source_snapshot"))}
    for name, key in (("trace", "trace_sha256"), ("env", "env_config_sha256"), ("agent", "agent_config_sha256")):
        if sha256(paths[name]) != report[key]:
            raise ValueError(f"Demonstration {name} SHA mismatch.")
    manifest_path = paths["source"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if report.get("source_manifest_sha256") and sha256(manifest_path) != report["source_manifest_sha256"]:
        raise ValueError("Demonstration source manifest SHA mismatch.")
    for name, expected in manifest["files"].items():
        if sha256(paths["source"] / name) != expected:
            raise ValueError(f"Demonstration source SHA mismatch: {name}")
    for name in ("grasp_seed", "validation_seed"):
        seed = manifest.get(name)
        if seed and sha256(paths["source"] / seed["snapshot_path"]) != seed["sha256"]:
            raise ValueError(f"Demonstration {name} JSON SHA mismatch.")
    validation_seed = artifact_path(report_path, report["seed_snapshot_file"])
    if sha256(validation_seed) != report["seed_snapshot_sha256"]:
        raise ValueError("Demonstration's separately declared validation seed SHA mismatch.")

    import numpy as np

    env_cfg = load_saved_yaml(paths["env"])
    agent_cfg = load_saved_yaml(paths["agent"])
    for key in ("actions", "observations"):
        expected = report[f"{key[:-1] if key == 'actions' else 'observation'}_mapping_sha256"]
        if mapping_sha256(env_cfg[key]) != expected:
            raise ValueError(f"Demonstration {key} mapping SHA mismatch.")
    if target_env is not None:
        target = load_saved_yaml(target_env.expanduser().resolve(strict=True))
        if target.get("stage") != env_cfg["stage"] or target.get("task_final_phase") != env_cfg["task_final_phase"]:
            raise ValueError("Target curriculum stage/final phase differs from the declared demonstration scope.")
        for key in ("actions", "observations", "upper_init_seed"):
            if mapping_sha256(target.get(key)) != mapping_sha256(env_cfg.get(key)):
                raise ValueError(f"Target environment {key} mapping differs from the demonstration.")
    if agent_cfg["policy"]["class_name"] != "ActorCritic" or agent_cfg["algorithm"]["class_name"] != "PPO":
        raise ValueError("BC currently supports the task's feed-forward ActorCritic PPO configuration only.")
    if not agent_cfg["empirical_normalization"]:
        raise ValueError("BC requires the same empirical normalization used by the PPO task.")
    if "critic" in env_cfg["observations"]:
        raise ValueError("An asymmetric critic requires matching critic demonstration observations; unsupported here.")

    with np.load(paths["trace"], allow_pickle=False) as trace:
        observations = trace["policy_observation"].copy()
        actions = trace["action"].copy()
        motor_checks = validate_motor_targets(trace, report, env_cfg, actions)
        scope_checks = validate_demonstration_scope(report_path, report, env_cfg, trace,
                                                   env_cfg["sim"]["dt"] * env_cfg["decimation"])
    if observations.ndim != 3 or actions.ndim != 3 or observations.shape[:2] != actions.shape[:2]:
        raise ValueError("Expected paired real observations (T,N,D) and actions (T,N,A), with no synthetic padding.")
    if observations.shape[0] < 2 or observations.shape[1] != report["num_envs"]:
        raise ValueError("Trace sample/environment count does not match its validation report.")
    if actions.shape[-1] != report["action_dimension"] or actions.shape[-1] != 35:
        raise ValueError("Trace action width does not match the validated 35-action task.")
    if observations.shape[-1] != report["observation_dimension"]:
        raise ValueError("Trace policy observation width does not match its report.")
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError("Demonstration contains non-finite observations or actions.")
    control_dt = env_cfg["sim"]["dt"] * env_cfg["decimation"]
    if abs(control_dt - report["control_dt"]) > 1e-9:
        raise ValueError("Demonstration control_dt differs from its saved environment configuration.")
    repositories = report.get("repositories")
    if not repositories:
        raise ValueError("Demonstration must record the IsaacLab and WBC-AGILE source git commits.")
    for name in ("IsaacLab", "WBC-AGILE"):
        saved = repositories[name]
        expected = saved["commit"] if isinstance(saved, dict) else saved
        actual = subprocess.run(["git", "-C", str(TRAINING_DIR / "vendor" / name), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True).stdout.strip()
        if actual != expected:
            raise ValueError(f"Demonstration {name} version differs: {expected} versus {actual}.")
    return dict(report=report, report_path=report_path, paths=paths, manifest=manifest,
                env_cfg=env_cfg, agent_cfg=agent_cfg, control_dt=control_dt,
                motor_checks=motor_checks, scope_checks=scope_checks,
                observations=observations.reshape(-1, observations.shape[-1]),
                actions=actions.reshape(-1, actions.shape[-1]))


def pretrain(args, data) -> Path:
    import numpy as np
    import torch
    import yaml
    import rsl_rl
    from rsl_rl.runners import OnPolicyRunner

    expected_rsl = TRAINING_DIR / "vendor" / "WBC-AGILE" / "agile" / "algorithms" / "rsl_rl"
    if not Path(rsl_rl.__file__).resolve().is_relative_to(expected_rsl.resolve()):
        raise RuntimeError("BC must use AGILE v1.2's bundled RSL-RL; launch with training/run_python.sh.")
    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    observations = torch.as_tensor(data["observations"], dtype=torch.float32, device=device)
    actions = torch.as_tensor(data["actions"], dtype=torch.float32, device=device)

    class RecordedObservationSchema:
        """Initialize the official runner from a real sample; never simulate steps."""
        num_envs = 1
        num_actions = actions.shape[-1]
        max_episode_length = round(data["env_cfg"]["episode_length_s"] / data["control_dt"])
        step_dt = data["control_dt"]
        unwrapped = None

        def get_observations(self):
            sample = observations[:1]
            return sample, {"observations": {"policy": sample}}

        def step(self, _actions):
            raise RuntimeError("Offline BC cannot execute or fabricate environment transitions.")

    schema = RecordedObservationSchema()
    schema.unwrapped = schema
    schema.device = device
    schema.cfg = SimpleNamespace(**data["env_cfg"])
    agent_cfg = copy.deepcopy(data["agent_cfg"])
    source_noise_std = float(agent_cfg["policy"]["init_noise_std"])
    agent_cfg["policy"]["init_noise_std"] = args.init_noise_std
    agent_cfg.update(device=str(device), logger="tensorboard", resume=False)
    runner = OnPolicyRunner(schema, copy.deepcopy(agent_cfg), log_dir=None, device=str(device))
    runner.logger_type = "tensorboard"  # save() uses this even without learn().
    indices = torch.randperm(len(actions), device=device)
    validation_count = max(1, min(len(actions) - 1, round(len(actions) * args.validation_fraction)))
    validation_indices, train_indices = indices[:validation_count], indices[validation_count:]
    runner.obs_normalizer.train()
    with torch.no_grad():
        for batch in observations[train_indices].split(args.batch_size):
            runner.obs_normalizer(batch)
    runner.obs_normalizer.eval()
    runner.privileged_obs_normalizer.load_state_dict(runner.obs_normalizer.state_dict())
    runner.privileged_obs_normalizer.eval()
    normalized = runner.obs_normalizer(observations).detach()
    optimizer = torch.optim.Adam(runner.alg.policy.actor.parameters(), lr=args.learning_rate)
    output = args.output_dir or TRAINING_DIR / "logs" / "bc" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(data["paths"]["source"], output / "source")
    shutil.copy2(Path(__file__), output / "source" / "pretrain_bc.py")
    manifest = json.loads((output / "source" / "manifest.json").read_text())
    manifest["files"]["pretrain_bc.py"] = sha256(output / "source" / "pretrain_bc.py")
    write_report(output / "source" / "manifest.json", manifest)
    (output / "params").mkdir()
    shutil.copy2(data["paths"]["env"], output / "params" / "env.yaml")
    (output / "params" / "agent.yaml").write_text(yaml.dump(agent_cfg, sort_keys=False))
    (output / "demonstration").mkdir()
    shutil.copy2(data["report_path"], output / "demonstration" / "report.json")
    shutil.copy2(data["paths"]["trace"], output / "demonstration" / "trace.npz")
    shutil.copy2(Path(data["scope_checks"]["rollout_plan"]), output / "demonstration" / "rollout_plan.json")
    report = runtime_report(args, "behavior_cloning", output / "source")
    report.update(status="training", task=data["report"]["task"], stage=data["env_cfg"]["stage"],
                  task_scope=data["report"]["scope"], demonstration_eligible=True, full_delivery_success=False,
                  demonstration_report=str(output / "demonstration" / "report.json"),
                  demonstration_trace_sha256=sha256(output / "demonstration" / "trace.npz"),
                  observation_dimension=observations.shape[-1], action_dimension=actions.shape[-1],
                  samples=len(actions), validation_samples=validation_count,
                  validation_scope="Random held-out samples from the same validated rollout; not independent episode success.",
                  action_mapping_sha256=mapping_sha256(data["env_cfg"]["actions"]),
                  observation_mapping_sha256=mapping_sha256(data["env_cfg"]["observations"]),
                  critic_trained=False, ppo_optimizer="fresh", synthetic_observations=0, physical_rollouts=0,
                  source_agent_init_noise_std=source_noise_std, exploration_init_noise_std=args.init_noise_std,
                  exploration_noise_semantics="PPO sampling distribution hyperparameter; joint action scales/offsets/clip and observation mapping unchanged.",
                  motor_checks=data["motor_checks"],
                  demonstration_scope=data["report"]["demonstration_scope"], scope_checks=data["scope_checks"],
                  history=[])
    report_path = output / "run_report.json"
    write_report(report_path, report)
    started = time.monotonic()
    best_validation = float("inf")
    try:
        for epoch in range(args.epochs):
            runner.alg.policy.actor.train()
            permutation = train_indices[torch.randperm(len(train_indices), device=device)]
            squared_sum = 0.0
            for batch in permutation.split(args.batch_size):
                prediction = runner.alg.policy.act_inference(normalized[batch])
                loss = torch.nn.functional.mse_loss(prediction, actions[batch])
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite BC loss.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(runner.alg.policy.actor.parameters(), 1.0)
                optimizer.step()
                squared_sum += float(loss.item()) * len(batch)
            runner.alg.policy.actor.eval()
            with torch.no_grad():
                validation = torch.nn.functional.mse_loss(runner.alg.policy.act_inference(normalized[validation_indices]), actions[validation_indices]).item()
            record = {"epoch": epoch + 1, "train_mse": squared_sum / len(train_indices), "validation_mse": validation}
            report["history"].append(record)
            if validation < best_validation:
                best_validation = validation
                runner.save(str(output / "model_bc.pt"), infos={"behavior_cloning": True, "demonstration_eligible": True,
                            "scope": report["task_scope"], "action_mapping_sha256": report["action_mapping_sha256"],
                            "critic_trained": False, "epoch": epoch + 1,
                            "demonstration_scope": data["report"]["demonstration_scope"],
                            "exploration_init_noise_std": args.init_noise_std})
            if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
                print("BC_EPOCH", json.dumps(record), flush=True)
                write_report(report_path, report)
        report.update(status="completed", best_validation_mse=best_validation,
                      checkpoint=str(output / "model_bc.pt"), checkpoint_sha256=sha256(output / "model_bc.pt"))
    except BaseException as error:
        report.update(status="failed", exception=repr(error))
        raise
    finally:
        report["wall_seconds"] = time.monotonic() - started
        write_report(report_path, report)
    print("BC_COMPLETE", json.dumps({"checkpoint": report["checkpoint"], "best_validation_mse": best_validation,
                                      "scope": report["task_scope"], "closed_loop_evaluation_required": True}), flush=True)
    return output


def main() -> None:
    configure_local_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Physical validate_seed report with demonstration_eligible=true.")
    parser.add_argument("--target_env", type=Path, help="Optionally require an independently saved target env.yaml to have identical mappings.")
    parser.add_argument("--validate_only", action="store_true", help="Validate the real data/provenance without training or importing Torch.")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--init_noise_std", type=float, default=.1,
                        help="Initial PPO exploration standard deviation after BC; does not change action mapping.")
    parser.add_argument("--validation_fraction", type=float, default=.1)
    parser.add_argument("--num_threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.num_threads) < 1 or args.learning_rate <= 0 or args.init_noise_std <= 0 or not 0 < args.validation_fraction < 1:
        parser.error("Epochs, batch size, threads and learning rate must be positive; validation fraction must be in (0,1).")
    try:
        data = validate_demonstration(args.report, args.target_env)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    if args.validate_only:
        print("BC_DEMONSTRATION_VALID", json.dumps({"report": str(data["report_path"]),
              "samples": len(data["actions"]), "observation_dimension": data["observations"].shape[-1],
              "action_dimension": data["actions"].shape[-1], "scope": data["report"]["scope"]}), flush=True)
        return
    pretrain(args, data)


if __name__ == "__main__":
    main()
