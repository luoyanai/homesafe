"""CPU tensor invariants. Run with training/run_python.sh; never opens Kit."""
from __future__ import annotations
import json
from types import SimpleNamespace as NS
import torch
from manipulation.joint_mapping import ALL_43, VELOCITY_HEIGHT_UPPER_31, ARM_SUFFIXES, FINGER_SUFFIXES
from single_bottle.controller import RightBottleController, finger_synergy
from single_bottle.schema import LEFT_REST_ARM, LEFT_REST_FINGERS, RIGHT_CLOSED, OBSERVATION_DIM
from single_bottle import mdp


def check_reward_units():
    """Manager-delivered returns, without Kit or claims of physical success."""
    import math
    z = torch.zeros(16)
    action = torch.zeros(16, 8)
    slip = torch.zeros(16, 3)
    yes, no = torch.ones(16, dtype=torch.bool), torch.zeros(16, dtype=torch.bool)
    delivered = {}
    for dt in (.01, .02):
        baseline = mdp.reward_rate(z, z, z, no, no, action, z, slip, dt)*dt
        events = {
            "hand_metre": (z+1., z, z, no, no, 80.),
            "route_metre": (z, z+1., z, no, no, 60.),
            "phase": (z, z, z+1., no, no, 20.),
            "success": (z, z, z, yes, no, 200.),
            "failure": (z, z, z, no, yes, -200.),
        }
        delivered[str(dt)] = {}
        for name, (hand, route, phase, success, failed, expected) in events.items():
            result = mdp.reward_rate(hand, route, phase, success, failed, action, z, slip, dt)*dt-baseline
            assert torch.allclose(result, z+expected, atol=2.e-5, rtol=0.)
            delivered[str(dt)][name] = result[0].item()
        # Equal elapsed time has equal cost; doubling duration doubles it.
        rate = mdp.reward_rate(z, z, z, no, no, action+1., z+math.radians(15.),
                               slip+torch.tensor((.01, 0., 0.)), dt)
        for seconds in (1., 2.):
            assert torch.allclose(rate*dt*round(seconds/dt), z-.52*seconds, atol=1.e-6)
    # Exhaust every combination of four failure reasons, including simultaneous
    # payload loss and tip. The event is OR'd once, never summed per reason.
    bits = torch.tensor([[bool(i & (1 << k)) for k in range(4)] for i in range(16)])
    failed = mdp.failure_mask(bits[:, 0].float(), bits[:, 1].float(), bits[:, 2], bits[:, 3])
    assert torch.equal(failed, bits.any(-1))
    reward = mdp.reward_rate(z, z, z, no, failed, action, z, slip, .02)*.02
    assert torch.allclose(reward, -.002-200.*bits.any(-1).float(), atol=2.e-5)
    # Synthetic equal-quality paths: finite event totals and elapsed-time costs.
    # A held timeout has no invented terminal penalty or critic bootstrap here.
    def total(seconds, hand_m, route_m, phases, success=False, failure=False):
        rate = mdp.reward_rate(z+hand_m, z+route_m, z+phases, yes if success else no,
            yes if failure else no, action, z+math.radians(10.),
            slip+torch.tensor((.005, 0., 0.)), .02)
        finite = rate*.02 + .02*(.1+.4/3+.1)
        return (finite-seconds*(.1+.4/3+.1))[0].item()
    ranks = {"success_100s": total(100., .35, 4.924704291, 4, success=True),
             "held_stall_150s": total(150., .35, 0., 4),
             "partial_route_drop_20s": total(20., .35, .2, 4, failure=True),
             "early_drop_8s": total(8., .2, 0., 2, failure=True)}
    assert ranks["success_100s"] > ranks["held_stall_150s"] > ranks["partial_route_drop_20s"] > ranks["early_drop_8s"]
    return {"passed": True, "semantic_version": mdp.REWARD_SEMANTICS["version"],
        "delivered_finite_returns": delivered, "running_cost_per_second_test": -.52,
        "failure_mask_combinations": 16, "theoretical_raw_return_ranking": ranks,
        "ranking_is_physical_simulation_evidence": False}


def run():
    torch.set_num_threads(1)
    n = 1000
    names, upper_names = list(ALL_43), list(VELOCITY_HEIGHT_UPPER_31)
    uid = [names.index(name) for name in upper_names]
    q = torch.zeros(n, 43)
    for suffix, value in zip(ARM_SUFFIXES, LEFT_REST_ARM): q[:, names.index(f"left_{suffix}_joint")] = value
    for suffix, value in zip(FINGER_SUFFIXES, LEFT_REST_FINGERS): q[:, names.index(f"left_hand_{suffix}_joint")] = value
    target = q.clone()
    root = torch.zeros(n, 13); root[:, 2] = .74; root[:, 3] = 1.
    b = root.clone(); b[:, :3] = torch.tensor((.40, -.22, 1.04))
    body = torch.zeros(n, 4, 13); body[..., 3] = 1.
    body[:, 1, :3] = b[:, :3]-torch.tensor((.125, .04, 0.))
    limits = torch.stack((-torch.ones_like(q)*3.14, torch.ones_like(q)*3.14), -1)
    jac = torch.zeros(n, 4, 6, 49)
    arm_ids = [names.index(f"right_{suffix}_joint") for suffix in ARM_SUFFIXES]
    for k in range(6): jac[:, 1, k, 6+arm_ids[k]] = .3 if k < 3 else 1.
    data = NS(joint_pos=q, joint_pos_target=target, joint_pos_limits=limits, joint_vel=torch.zeros_like(q),
        body_pos_w=body[..., :3], body_quat_w=body[..., 3:7], body_com_pos_w=body[..., :3]-.01,
        body_link_state_w=body, body_link_vel_w=body[..., 7:], root_state_w=root,
        root_pos_w=root[:, :3], root_quat_w=root[:, 3:7], root_lin_vel_w=root[:, 7:10],
        root_ang_vel_w=root[:, 10:], applied_torque=torch.zeros_like(q),
        joint_effort_limits=torch.ones_like(q)*100., projected_gravity_b=torch.tensor((0., 0., -1.)).expand(n, -1))
    body_names = ["pelvis", "right_hand_palm_link", "left_ankle_roll_link", "right_ankle_roll_link"]
    class Robot:
        is_fixed_base = False
        joint_names = names
        root_physx_view = NS(get_jacobians=lambda: jac)
        def find_bodies(self, request, preserve_order=False):
            request = [request] if isinstance(request, str) else request
            return [body_names.index(x) for x in request], list(request)
        def find_joints(self, request, preserve_order=False): return [names.index(x) for x in request], list(request)
    robot = Robot(); robot.data = data
    upper = NS(_joint_names=upper_names, _joint_ids=uid, action_dim=31, _scale=torch.ones(1, 31)*.25,
               _offset=torch.ones(1, 31)*.1, cfg=NS(clip=None))
    manager = NS(active_terms=["upper_body_joint_pos", "lower_body_joint_pos"], action_term_dim=[31, 4],
                 get_term=lambda name: upper if name.startswith("upper") else NS(action_dim=4))
    bottle_data = NS(root_state_w=b, root_pos_w=b[:, :3], root_link_pos_w=b[:, :3], root_quat_w=b[:, 3:7], root_lin_vel_w=b[:, 7:10], root_ang_vel_w=b[:, 10:])
    scene = {"robot": robot, "bottle_right": NS(data=bottle_data), "bottle_left": NS(data=NS(root_state_w=b.clone()))}
    for digit in ("thumb", "index", "middle"):
        matrix = torch.zeros(n, 1, 1, 3); matrix[..., 0] = 1.
        scene[f"right_{digit}_contact"] = NS(data=NS(force_matrix_w=matrix))
    scene["bottle_right_support"] = NS(data=NS(force_matrix_w=torch.zeros(n, 1, 1, 3)))
    scene["body_contacts"] = NS(body_names=body_names, data=NS(net_forces_w=torch.zeros(n, 4, 3)))
    class Scene(dict): pass
    scene = Scene(scene); scene.env_origins = torch.zeros(n, 3)
    cfg = NS(right_xyz_residual_m=.03, right_rotation_residual_rad=.25, right_cartesian_speed_m_s=.035,
        right_orientation_speed_rad_s=.2, right_pick_only=True, bottle_rest_z=.8853959536,
        right_compact_target_heading=(.3, -.22, .30), right_corridor_center_y=.74864,
        right_retract_ready_distance_m=.035, right_retract_ready_bottle_speed_m_s=.03,
        right_retract_speed_estimator="world_link_position_fd", right_retract_speed_window_s=.10,
        right_route_waypoints=((0., 0., 0.), (-.19, 0., 0.)))
    env = NS(num_envs=n, device="cpu", step_dt=.02, common_step_counter=0, scene=scene, cfg=cfg, action_manager=manager)
    c = RightBottleController(env); env.right_controller = c
    a = torch.zeros(n, 8)
    get = mdp.get_targets
    targets = {"hand_target_world": body[:, 1, :3]+c.active_grasp_offset,
        "phase": torch.zeros(n, dtype=torch.long), "grip_prior": torch.zeros(n),
        "latch_allowed": torch.zeros(n, dtype=torch.bool), "lower_command_normalized": torch.tensor((0., 0., 0., 1.)).expand(n, -1)}
    mdp.get_targets = lambda _: targets
    before_q, before_b = q.clone(), b.clone()
    old = c.previous_motor.clone()
    out = c.command(a)
    assert out.shape == (n, 35) and torch.isfinite(out).all()
    assert torch.allclose(c.previous_motor, old, atol=1.e-7)  # zero error retains motor anchor
    assert torch.allclose(out[:, :31]*c.scale+c.offset, old, atol=1.e-7)
    assert torch.equal(q, before_q) and torch.equal(b, before_b)
    # The actor cannot touch AGILE navigation or the physical left targets.
    targets["hand_target_world"] += .05
    targets["grip_prior"].fill_(1.)
    targets["phase"].fill_(3)
    previous = c.previous_motor.clone()
    for _ in range(200):
        action = torch.rand(n, 8)*2.-1.
        out = c.command(action)
        delta = (c.previous_motor-previous).abs()
        assert delta[:, c.finger_upper_ids].max() <= .010001
        assert delta.max() <= .020001
        assert torch.equal(out[:, 31:], targets["lower_command_normalized"])
        previous = c.previous_motor.clone()
    left = [upper_names.index(f"left_{suffix}_joint") for suffix in ARM_SUFFIXES]
    assert torch.allclose(c.previous_motor[:, left], torch.tensor(LEFT_REST_ARM).expand(n, -1), atol=1.e-7)
    assert (c.integral_bias.abs() <= .150001).all()
    assert torch.equal(q, before_q) and torch.equal(b, before_b)
    # Partial reset preserves unrelated environments, including calibration.
    snapshot = c.previous_motor.clone(); c.reset(torch.tensor([0]))
    assert torch.equal(c.previous_motor[1:], snapshot[1:])
    for bad in (torch.zeros(n, 12), torch.full((n, 8), float("nan"))):
        try: c.policy_domain.apply(bad)
        except ValueError: pass
        else: raise AssertionError("invalid policy action accepted")
    f, fraction = finger_synergy(torch.ones(n), torch.ones(n), torch.tensor(RIGHT_CLOSED))
    assert torch.allclose(fraction[:, 1]+fraction[:, 2], torch.full((n,), 2.))
    mdp.get_targets = get
    s = mdp._state(env); s["phase"].fill_(3); s["anchor"][:] = b[:, :3]
    def tick():
        env.common_step_counter += 1
        mdp.update(env)
    # A first position needs five subsequent control intervals, not five samples.
    for _ in range(5):
        tick()
        assert not s["position_window_speed_valid"].any()
    before_history = s["retract_position_history"].clone()
    mdp.update(env); mdp.measure(env); mdp.diagnostic_state(env)
    assert torch.equal(before_history, s["retract_position_history"])
    tick(); assert s["position_window_speed_valid"].all()
    # Inside the existing compact box but still 10cm from the real target.
    for _ in range(30): tick()
    assert (s["phase"] == 3).all() and (s["hold"] == 0.).all()
    assert mdp.measure(env)["compact"].all()
    # Partial natural reset clears history and validity only for selected clones.
    import sys
    import types
    from unittest.mock import patch
    fake_isaaclab = types.ModuleType("isaaclab")
    fake_envs = types.ModuleType("isaaclab.envs")
    fake_mdp = types.ModuleType("isaaclab.envs.mdp")
    fake_mdp.reset_scene_to_default = lambda *args, **kwargs: None
    fake_isaaclab.envs = fake_envs; fake_envs.mdp = fake_mdp
    robot.write_joint_state_to_sim = lambda *args, **kwargs: None
    robot.set_joint_position_target = lambda *args, **kwargs: None
    preserved = {k: s[k][1:].clone() for k in ("retract_position_history", "retract_position_count", "position_window_speed_valid")}
    with patch.dict(sys.modules, {"isaaclab": fake_isaaclab, "isaaclab.envs": fake_envs, "isaaclab.envs.mdp": fake_mdp}):
        mdp.reset_natural(env, torch.tensor([0]))
    assert not s["retract_position_history"][0].any() and s["retract_position_count"][0] == 0
    assert not s["position_window_speed_valid"][0]
    assert all(torch.equal(s[k][1:], value) for k, value in preserved.items())
    for _ in range(5):
        tick(); assert not s["position_window_speed_valid"][0]
    tick(); assert s["position_window_speed_valid"].all()
    s["phase"].fill_(3)
    b[:, :3] = mdp.compact_target(env, mdp.measure(env))
    # Real position moves .1m/s while instantaneous COM velocity reads zero.
    b[:, 7] = 0.
    for _ in range(30):
        b[:, 0] += .002; root[:, 0] += .002; tick()
        assert (s["phase"] == 3).all()
    assert torch.allclose(s["position_window_speed"], torch.full((n,), .1), atol=1.e-5)
    assert (s["hold"] == 0.).all() and not mdp.measure(env)["retract_ready"].any()
    # Static link positions may become ready despite nonzero instant COM speed.
    b[:, 7] = .031
    for _ in range(5): tick()
    assert mdp.measure(env)["retract_ready"].all()
    assert (s["phase"] == 3).all()
    for _ in range(15): tick()
    assert (s["phase"] == 3).all()
    # A real displacement breaks the continuous readiness window.
    b[:, 0] += .02; tick()
    assert (s["hold"] == 0.).all()
    for _ in range(4):
        tick(); assert (s["hold"] == 0.).all()
    tick()  # the complete position window is stationary again
    assert mdp.measure(env)["retract_ready"].all()
    for _ in range(23):
        tick(); assert (s["phase"] == 3).all() and not s["success"].any()
    for _ in range(4): tick()
    assert s["success"].all() and (s["phase"] == 4).all()
    assert torch.equal(s["lower_command"][:, :3], torch.zeros(n, 3))
    # Carry speed must not close navigation after phase4.
    cfg.right_pick_only = False
    s["waypoint"].fill_(1)
    b[:, 7] = .15; root[:, 7] = .15; b[:, 0] += .01
    tick()
    assert s["walk_allowed"].all() and (s["lower_command"][:, :3].abs().sum(-1) > 0.).all()
    assert not mdp.measure(env)["retract_ready"].any()
    cfg.right_pick_only = True
    tick(); assert not s["success"].any()
    root[:, 7] = 0.; tick(); assert s["success"].all()
    scene["right_thumb_contact"].data.force_matrix_w.zero_()
    tick(); assert not s["success"].any()
    scene["right_thumb_contact"].data.force_matrix_w[..., 0] = 1.
    tick(); assert s["success"].all()
    assert mdp.observe_task(env).shape == (n, 48) and OBSERVATION_DIM == 151
    previous_tick = s["last_tick"]; phase = s["phase"].clone()
    diag = mdp.diagnostic_state(env)
    assert s["last_tick"] == previous_tick and torch.equal(s["phase"], phase)
    assert diag["feet_link_pose"].shape == (n, 2, 7)
    assert torch.allclose(diag["retraction_target_error_m"], torch.full((n,), .03), atol=1.e-6)
    assert torch.allclose(diag["payload_linear_speed"], torch.full((n,), .15))
    assert torch.equal(diag["instant_com_speed"], diag["payload_linear_speed"])
    assert diag["position_window_speed_valid"].all()
    # Compare real navigation outputs and memory with the frozen V1 module.
    import ast
    import importlib.util
    from copy import deepcopy
    from pathlib import Path
    frozen = Path(__file__).resolve().parents[1]/"releases/20261111_right_single_v1/saferobot/training/single_bottle"
    v4_frozen = Path(__file__).resolve().parents[1]/"releases/20261112_loaded_walk_v4_aisle45/saferobot/training/single_bottle/mdp.py"
    v4_tree, current_tree = ast.parse(v4_frozen.read_text()), ast.parse(Path(mdp.__file__).read_text())
    def route_ast(tree, name):
        node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
        return ast.dump(ast.Module(body=node.body, type_ignores=[]))
    # V4 already added opt-in corridor correction. Preserve that exact body;
    # the original V1 default branch is independently compared numerically below.
    assert route_ast(v4_tree, "route_command") == route_ast(current_tree, "waypoint_route_command")
    spec = importlib.util.spec_from_file_location("single_bottle._frozen_v1_cpu", frozen/"mdp.py")
    v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
    cfg_tree = ast.parse((frozen/"env_cfg.py").read_text())
    cfg.right_route_waypoints = ast.literal_eval(next(x.value for x in ast.walk(cfg_tree)
        if isinstance(x, ast.Assign) and any(isinstance(y, ast.Name) and y.id == "right_route_waypoints" for y in x.targets)))
    for waypoint in range(len(cfg.right_route_waypoints)):
        for yaw in (0., .7, -1.4):
            root[:, 3] = torch.cos(torch.tensor(yaw/2.)); root[:, 6] = torch.sin(torch.tensor(yaw/2.))
            s["phase"].fill_(4); s["walk_allowed"].fill_(True); s["route_done"].zero_()
            s["waypoint"].fill_(waypoint)
            left_state, right_state = deepcopy(s), deepcopy(s)
            current = mdp.route_command(env, left_state, mdp.measure(env))
            baseline = v1.route_command(env, right_state, v1.measure(env))
            assert torch.equal(current, baseline)
            assert all(torch.equal(left_state[k], right_state[k]) for k in left_state if torch.is_tensor(left_state[k]))
    root[:, 3] = 1.; root[:, 6] = 0.
    s["phase"].fill_(4)
    # Every task calculation is invariant to the unrelated left bottle.
    task = mdp.observe_task(env).clone(); scene["bottle_left"].data.root_state_w.fill_(float("nan"))
    assert torch.equal(task, mdp.observe_task(env))
    # Failure produces an explicit terminal penalty, not a free early exit.
    scene["body_contacts"].data.net_forces_w[:, 0, 0] = 41.
    env.common_step_counter += 1; mdp.update(env)
    assert (s["reward"] < 0.).all()
    reward_units = check_reward_units()
    return {"passed": True, "clones": n, "policy_width": 151, "actions": 8,
            "reward_units": reward_units,
            "no_Kit_or_GPU_started": True, "physical_simulation_evidence": False,
            "checks": ["finite35_affine", "zero_error_motor_anchor", "left_rest_independent",
                "no_physics_state_writes", "arm_finger_rate_hard_limits", "no_actor_navigation",
                "partial_reset", "input_validation", "differential_synergy", "stable_pick_zero_walking",
                "task48_policy151", "diagnostics_read_only", "left_bottle_task_invariance", "terminal_failure_penalty",
                "retract_actual_target_required", "position_motion_overrides_zero_instant_speed",
                "stationary_position_ready_with_nonzero_instant_speed", "five_interval_warmup",
                "partial_natural_reset_clears_history", "same_tick_reads_do_not_update_history",
                "retract_continuous_half_second", "carry_speed_does_not_close_walk_gate",
                "pick_current_payload_standing", "navigation_v4_body_unchanged_and_33_default_states_match_frozen_v1"]}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
