"""Evaluation-only frozen AGILE balance ablation; not nominal continuation.

Reads native physics, updates only teacher history and issued joint targets.
No support IK, actor residual, release logic, root/state setters or physics edits.
The caller keeps the verified environment, cold49 restore and physical assets.
"""
import torch


def compute_targets(env):
    d = env.robot.data
    cmd = torch.zeros((env.num_envs, 4), device=env.device)
    cmd[:, 3] = .70
    teacher_obs = torch.cat((cmd, d.root_lin_vel_b, d.root_ang_vel_b, d.projected_gravity_b,
                             d.joint_pos[:, env.nohand_ids] - d.default_joint_pos[:, env.nohand_ids],
                             d.joint_vel[:, env.nohand_ids] * .1, env.teacher_raw), dim=-1)
    if teacher_obs.shape != (env.num_envs, 83):
        raise RuntimeError('Balance ablation requires original AGILE83 observation')
    with torch.no_grad():
        raw = env.teacher(teacher_obs)
    if raw.shape != (env.num_envs, 12) or not bool(torch.isfinite(raw).all()):
        raise RuntimeError('Balance ablation requires finite AGILE12 output')
    env.teacher_raw.copy_(raw)
    # Upper body, waist and hand references retain the recorded issued targets.
    target = env.start_target.clone()
    target[:, env.leg_ids] = (raw * env.teacher_scale + d.default_joint_pos[:, env.leg_ids]).clamp(
        env.low[:, env.leg_ids], env.high[:, env.leg_ids])
    blend = (env.clock / .20).clamp(0, 1)[:, None]
    target = (env.start_target * (1-blend) + target * blend).clamp(env.low, env.high)
    env.targets.add_((target-env.targets).clamp(-env.slew*env.step_dt, env.slew*env.step_dt))
    env.targets.clamp_(env.low, env.high)
