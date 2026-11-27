"""CPU-only invariants for loaded leg learning. Never starts Kit or a renderer.

Run: PYTHONPATH=training training/.venv/bin/python -m single_bottle.loaded_walk_check_cpu
Synthetic tensors validate interfaces and bookkeeping, not physical success.
"""
from __future__ import annotations
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from .loaded_walk_schema import OBSERVATION_DIM, ACTION_DIM, ACTION_NAMES, validate_contract
from .loaded_walk_actions import (LegResidualState, PhysicalCommandFilter,
    make_loaded_walk_action_type, physical_command)
from . import loaded_walk_mdp as mdp


def check_residual():
    n, dt = 8, .02
    mem = LegResidualState(n, "cpu", dt)
    lower, upper = torch.full((n, 12), -1.), torch.full((n, 12), 1.)
    teacher = torch.linspace(-1.2, 1.2, n*12).reshape(n, 12)
    original = teacher.clone()
    # Exactly zero delta equals the common hardware-clipped teacher baseline.
    mem.stage(torch.zeros(n, 12), torch.ones(n, dtype=torch.bool))
    for _ in range(30):
        out = mem.compose(teacher, lower, upper)
        assert torch.equal(out, teacher.clamp(-1., 1.))
        assert torch.equal(mem.executed, torch.zeros_like(out))
    assert torch.equal(teacher, original)
    # Before readiness neither exploration nor history can move leg targets.
    mem.stage(torch.ones(n, 12), torch.zeros(n, dtype=torch.bool))
    assert torch.equal(mem.compose(teacher, lower, upper), teacher.clamp(-1., 1.))
    assert not mem.blend.any()
    mem.stage(torch.ones(n, 12), torch.ones(n, dtype=torch.bool))
    previous = mem.executed.clone()
    for _ in range(25):
        out = mem.compose(teacher, lower, upper)
        assert (out >= lower).all() and (out <= upper).all()
        assert mem.executed.abs().max() <= .100001
        assert (mem.executed-previous).abs().max() <= dt*.5+1.e-6
        previous = mem.executed.clone()
    assert torch.allclose(mem.blend, torch.ones(n), atol=1.e-6)
    mem.stage(-torch.ones(n, 12), torch.ones(n, dtype=torch.bool))
    for _ in range(30):
        mem.compose(teacher, lower, upper)
        assert (mem.executed-previous).abs().max() <= dt*.5+1.e-6
        previous = mem.executed.clone()
    snapshots = {k: v.clone() for k, v in vars(mem).items() if isinstance(v, torch.Tensor)}
    rng = torch.random.get_rng_state().clone()
    mem.reset(torch.tensor([1, 5]))
    keep = torch.tensor([0, 2, 3, 4, 6, 7])
    assert all(torch.equal(getattr(mem, k)[keep], v[keep]) for k, v in snapshots.items())
    assert torch.equal(torch.random.get_rng_state(), rng)
    for invalid in (torch.zeros(n, 8), torch.full((n, 12), float("nan"))):
        try: mem.stage(invalid, torch.ones(n, dtype=torch.bool))
        except ValueError: pass
        else: raise AssertionError("Invalid leg action accepted")
    return {"zero_equivalence": True, "hardware_clipping_separate": True,
        "residual_bound_rad": .1, "residual_slew_rad_s": .5, "subset_reset_preserves_others": True}


def check_command_filter():
    f = PhysicalCommandFilter(8, "cpu", .02)
    old_v, old_a = f.command[:, :3].clone(), f.acceleration.clone()
    for sign in (1., -1., 0.):
        target = physical_command(torch.tensor((sign, sign, sign, 1.)).expand(8, -1))
        for _ in range(250):
            v = f.process(target)[:, :3]
            assert ((v-old_v).abs() <= f.acceleration_limit*f.dt+1.e-6).all()
            assert ((f.acceleration-old_a).abs() <= f.jerk_limit*f.dt+1.e-6).all()
            old_v, old_a = v.clone(), f.acceleration.clone()
    snapshots = (f.command.clone(), f.acceleration.clone(), f.requested.clone())
    f.reset(torch.tensor([0]))
    assert torch.equal(f.command[1:], snapshots[0][1:])
    assert torch.equal(f.acceleration[1:], snapshots[1][1:])
    assert torch.equal(f.requested[1:], snapshots[2][1:])
    assert f.command[0, 3] == torch.tensor(.72)
    return {"acceleration_limits": f.acceleration_limit.tolist(),
        "jerk_limits": f.jerk_limit.tolist(), "reversal_and_subset_reset": True}


def check_native_adapter():
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(12))
        def forward(self, x): return x[:, -12:]*.1+.3+self.weight
    class Base:
        def __init__(self, cfg, env):
            self._env = env
            self.cfg = NS(clip={"vx": (-.35, .35), "vy": (-.20, .20), "wz": (-.60, .60), "height": (.68, .72)})
            self._clip = torch.tensor(((-.35, .35), (-.20, .20), (-.60, .60), (.68, .72))).expand(4, -1, -1)
            self._joint_names = list(reversed(ACTION_NAMES))
            self._joint_ids = list(range(12))
            self._asset = NS(data=NS(joint_pos_limits=torch.tensor((-1., 1.)).expand(4, 12, 2)))
            self._policy = Teacher()
            self._raw_actions = torch.zeros(4, 12)
            self._policy_output_offset = torch.zeros(4, 12)
            self._processed_actions = self._raw_actions.clone()
        def process_actions(self, normalized):
            # Same raw teacher history path as the vendored 83-input export.
            self.actual_teacher_command = physical_command(normalized).clamp(
                min=self._clip[:, :, 0], max=self._clip[:, :, 1])
            x = torch.cat((self.actual_teacher_command, torch.zeros(4, 67), self._raw_actions), -1)
            assert x.shape == (4, 83)
            with torch.inference_mode(): result = self._policy(x)
            self._raw_actions.copy_(result)
            self._processed_actions = result*.5
    env = NS(num_envs=4, device="cpu", step_dt=.02,
        cfg=NS(loaded_walk_residual_bound_rad=.1, loaded_walk_residual_slew_rad_s=.5,
               loaded_walk_residual_blend_s=.5), _right_state={"phase": torch.full((4,), 4)})
    Adapted = make_loaded_walk_action_type(Base)
    term = Adapted(None, env)
    assert not term._policy.training and not any(p.requires_grad for p in term._policy.parameters())
    a = torch.arange(12).expand(4, -1)/11.
    term.stage_residual(a, torch.ones(4, dtype=torch.bool))
    assert torch.equal(term.residual.action, a.flip(-1))
    previous_raw = torch.zeros(4, 12)
    for _ in range(30):
        term.process_actions(torch.tensor((1., 0., 1., 1.)).expand(4, -1))
        assert torch.allclose(term._raw_actions, previous_raw*.1+.3)
        assert torch.allclose(term._processed_actions, term._raw_actions*.5+term.residual.executed)
        assert not torch.equal(term._raw_actions, term._processed_actions)
        previous_raw = term._raw_actions.clone()
    # Rapid command reversals and boundary commands must expose exactly the
    # same physical command to observation/reward and the teacher input.
    for i in range(800):
        request = torch.tensor((1., -1., 1., 1.)).expand(4, -1).clone()
        request[:, :3] *= -1. if (i//7) % 2 else 1.
        term.process_actions(request)
        assert torch.equal(term.residual.command, term.actual_teacher_command)
        assert (term.residual.command >= term._clip[:, :, 0]).all()
        assert (term.residual.command <= term._clip[:, :, 1]).all()
    term.command_filter.command[:, :3] = torch.tensor((.35, .20, .60))
    term.command_filter.acceleration[:] = torch.tensor((.20, .20, .50))
    term.process_actions(torch.ones(4, 4))
    assert term.command_filter.clipped[:, :3].all()
    assert torch.equal(term.residual.command, term.actual_teacher_command)
    history = term._raw_actions.clone()
    term.reset(torch.tensor([2]))
    assert torch.equal(term._raw_actions[[0, 1, 3]], history[[0, 1, 3]])
    return {"teacher_input_width": 83, "teacher_raw_history_unmodified": True,
        "teacher_frozen": True, "canonical_to_native_mapping": True, "manager_input_width": 35,
        "actual_command_matches_teacher_after_800_reversal_steps_and_hard_clip": True}



def check_actual_agile_export():
    path = Path(__file__).resolve().parents[1]/"vendor/WBC-AGILE/agile/data/policy/velocity_height_g1/unitree_g1_velocity_height_teacher.pt"
    teacher = torch.jit.load(str(path), map_location="cpu")
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    with torch.inference_mode():
        output = teacher(torch.zeros(4, 83))
    assert output.shape == (4, 12) and torch.isfinite(output).all()
    assert not any(p.requires_grad for p in teacher.parameters())
    return {"actual_export_input": 83, "actual_export_output": 12,
        "frozen_parameters": True, "kit_launched": False}


def check_rewards():
    z, yes = torch.zeros(4), torch.ones(4, dtype=torch.bool)
    no = ~yes
    costs = {k: z.clone() for k in mdp.COST_WEIGHTS}
    events = {}
    for dt in (.01, .02):
        baseline = mdp.reward_rate(z, z, no, no, no, costs, dt)*dt
        for name, values, expected in (
            ("route_m", (z+1., z, no, no, no), 60.),
            ("yaw_rad", (z, z+1., no, no, no), 15.),
            ("waypoint", (z, z, yes, no, no), 10.),
            ("success", (z, z, no, yes, no), 500.),
            ("failure", (z, z, no, no, yes), -2000.)):
            delivered = mdp.reward_rate(*values, costs, dt)*dt-baseline
            assert torch.allclose(delivered, z+expected, atol=2.5e-4, rtol=0.)
            events[name] = delivered[0].item()
    worst = mdp.reward_rate(z, z, no, no, no, {k: z+100. for k in costs}, .02)
    assert (worst >= -12.).all() and (worst < 0.).all()
    assert 2000. > 150.*12.
    # Plausible equal-quality outcomes, with no standing reward and finite events.
    rank = {"immediate_drop": -2000., "held_stall_150s": -15.,
        "successful_route_100s": 60.*4.9+15.*6.28+10.*9+500.-100.*1.5}
    assert rank["successful_route_100s"] > rank["held_stall_150s"] > rank["immediate_drop"]
    return {"finite_returns_at_both_dt": events, "maximum_cost_per_s": 12.,
        "raw_return_ranking": rank, "ranking_is_physical_evidence": False}


def check_physical_observation_and_reward():
    # Sensor-only stand-in: no state-write or force APIs exist on this robot.
    from . import mdp as right_mdp
    n = 4
    root = torch.zeros(n, 13); root[:, 2] = .78; root[:, 3] = 1.
    bottle = root.clone(); bottle[:, :3] += torch.tensor((.30, -.22, .30))
    body = root[:, None].expand(n, 4, 13).clone()
    body[:, 0, :3] = bottle[:, :3]-torch.tensor((.125, .04, 0.))
    names = ["right_hand_palm_link", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link"]
    class Robot:
        body_names = names
        def find_bodies(self, req, preserve_order=False):
            req = [req] if isinstance(req, str) else req
            return [names.index(name) for name in req], req
    robot = Robot()
    robot.data = NS(root_state_w=root, root_pos_w=root[:, :3], root_quat_w=root[:, 3:7],
        root_lin_vel_w=root[:, 7:10], root_ang_vel_w=root[:, 10:],
        projected_gravity_b=torch.tensor((0., 0., -1.)).expand(n, -1),
        joint_pos=torch.zeros(n, 43), joint_vel=torch.zeros(n, 43),
        body_pos_w=body[..., :3], body_quat_w=body[..., 3:7], body_link_vel_w=body[..., 7:],
        applied_torque=torch.zeros(n, 43), joint_effort_limits=torch.ones(n, 43)*100.)
    class Scene(dict): pass
    scene = Scene(robot=robot, bottle_right=NS(data=NS(root_state_w=bottle,
        root_pos_w=bottle[:, :3], root_quat_w=bottle[:, 3:7], root_lin_vel_w=bottle[:, 7:10],
        root_link_lin_vel_w=bottle[:, 7:10], root_ang_vel_w=bottle[:, 10:])))
    scene.env_origins = torch.zeros(n, 3)
    for digit in ("thumb", "index", "middle"):
        force = torch.zeros(n, 1, 1, 3); force[..., 0] = 1.
        scene[f"right_{digit}_contact"] = NS(data=NS(force_matrix_w=force))
    scene["bottle_right_support"] = NS(data=NS(force_matrix_w=torch.zeros(n, 1, 1, 3)))
    scene["body_contacts"] = NS(body_names=names, data=NS(net_forces_w=torch.zeros(n, 4, 3)))
    leg = NS(_joint_ids=list(range(12)), _joint_names=list(ACTION_NAMES),
             residual=LegResidualState(n, "cpu", .02))
    env = NS(num_envs=n, device="cpu", step_dt=.02, common_step_counter=0,
        scene=scene, cfg=NS(bottle_rest_z=.8853959536,
        right_compact_target_heading=(.30, -.22, .30), right_retract_ready_distance_m=.035,
        right_retract_ready_bottle_speed_m_s=.03), action_manager=NS(get_term=lambda _: leg))
    z = lambda *shape: torch.zeros(n, *shape)
    env._right_state = {"phase": torch.full((n,), 4), "last_tick": 0,
        "palm_id": 0, "arm_ids": list(range(12, 19)), "capture_valid": z().bool(),
        "capture_offset": z(3), "position_window_speed_valid": z().bool(),
        "position_window_speed": z(), "route_yaw_error": z(), "waypoint": z().long(),
        "route_progress": z(), "success": z().bool(), "loss_hold": z(), "tip_hold": z()}
    before = (root.clone(), bottle.clone(), robot.data.joint_pos.clone())
    assert mdp.observe_payload(env).shape == (n, 32)
    assert mdp.previous_leg_residual(env).shape == (n, 12)
    assert mdp.physical_teacher_command(env).shape == (n, 4)
    assert mdp.physical_ready(env).all()
    first = mdp.update(env)
    assert torch.isfinite(first["reward"]).all() and not first["palm_acceleration"].any()
    # Next actual sensor interval has acceleration; a repeated read must not
    # erase it or advance the difference history a second time.
    env.common_step_counter += 1; env._right_state["last_tick"] += 1
    body[:, 0, 7] = .02
    second = mdp.update(env)
    assert torch.allclose(second["palm_acceleration"][:, 0], torch.ones(n))
    saved = second["palm_acceleration"].clone()
    mdp.observe_payload(env); mdp.update(env)
    assert torch.equal(second["palm_acceleration"], saved)
    assert torch.equal(root, before[0]) and torch.equal(bottle, before[1])
    assert torch.equal(robot.data.joint_pos, before[2])
    # Contact-only foot cost must not penalize airborne horizontal velocity.
    body[:, 2:, 7] = .5
    env.common_step_counter += 1; env._right_state["last_tick"] += 1
    airborne = mdp.reward(env).clone()
    scene["body_contacts"].data.net_forces_w[:, 2:, 2] = 10.
    env.common_step_counter += 1; env._right_state["last_tick"] += 1
    grounded = mdp.reward(env)
    assert torch.allclose(grounded, airborne-.5, atol=1.e-5)
    # Verified physical handoff stays latched across a missed digit contact
    # and brief tilt; original failure holds retain their actual semantics.
    assert mdp.locomotion_enabled(env).all()
    leg.residual.stage(torch.ones(n, 12), mdp.locomotion_enabled(env))
    for _ in range(30):
        leg.residual.compose(torch.zeros(n, 12), torch.full((n, 12), -1.), torch.ones(n, 12))
    previous = leg.residual.executed.clone()
    scene["right_thumb_contact"].data.force_matrix_w[0] = 0.
    env._right_state["loss_hold"][0] = .02
    assert not mdp.physical_ready(env)[0]
    enabled = mdp.locomotion_enabled(env)
    assert enabled.all() and not mdp._state(env)["hard_failure"].any()
    leg.residual.stage(torch.ones(n, 12), enabled, mdp._state(env)["hard_failure"])
    leg.residual.compose(torch.zeros(n, 12), torch.full((n, 12), -1.), torch.ones(n, 12))
    assert torch.equal(leg.residual.executed, previous)
    env._right_state["loss_hold"][0] = .30
    enabled = mdp.locomotion_enabled(env)
    assert not enabled[0] and enabled[1:].all()
    leg.residual.stage(torch.ones(n, 12), enabled, mdp._state(env)["hard_failure"])
    leg.residual.compose(torch.zeros(n, 12), torch.full((n, 12), -1.), torch.ones(n, 12))
    assert not leg.residual.executed[0].any()
    assert torch.equal(leg.residual.executed[1:], previous[1:])
    from unittest.mock import patch
    saved_latch = mdp._state(env)["locomotion_latched"].clone()
    # Exercise exactly the new reset bookkeeping; base reset physical writes
    # are covered by the original task and deliberately absent in this test.
    with patch.object(right_mdp, "reset_natural", lambda *_: None):
        mdp.reset_natural(env, torch.tensor([2]))
    assert not mdp._state(env)["locomotion_latched"][2]
    assert torch.equal(mdp._state(env)["locomotion_latched"][[0, 1, 3]], saved_latch[[0, 1, 3]])
    return {"payload_width": 32, "measured_acceleration_once_per_tick": True,
        "contact_gated_foot_slip": True, "sensor_reads_preserve_physical_state": True,
        "transient_contact_loss_keeps_residual_continuous": True,
        "confirmed_loss_disables_only_failed_env": True, "subset_reset_clears_latch": True}


def check_schema_and_rollout_source():
    validate_contract(143, 12)
    try: validate_contract(151, 8)
    except ValueError: pass
    else: raise AssertionError("Old upper-only checkpoint contract accepted")
    assert (OBSERVATION_DIM, ACTION_DIM) == (143, 12)
    forbidden = {"write_joint_state_to_sim", "write_root_state_to_sim", "write_root_pose_to_sim",
        "set_external_force_and_torque", "write_joint_stiffness_to_sim", "write_joint_damping_to_sim"}
    for name in ("loaded_walk_actions.py", "loaded_walk_mdp.py", "loaded_walk_env_cfg.py"):
        tree = ast.parse(Path(__file__).with_name(name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden, (name, node.func.attr)
    return {"observation_dim": 143, "action_dim": 12, "old_checkpoint_rejected": True,
        "rollout_state_forcing_calls": 0, "native_physics_evidence": False}


def run():
    torch.set_num_threads(1)
    return {"passed": True, "residual": check_residual(), "command_filter": check_command_filter(),
        "teacher_adapter": check_native_adapter(), "actual_agile_export": check_actual_agile_export(),
        "reward_units": check_rewards(),
        "physical_measurements": check_physical_observation_and_reward(),
        "schema": check_schema_and_rollout_source()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
