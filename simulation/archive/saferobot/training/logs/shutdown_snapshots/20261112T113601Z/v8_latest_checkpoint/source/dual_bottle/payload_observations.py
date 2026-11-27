"""Append-only measured payload feedback; no actuator or physical state writes."""
from __future__ import annotations
import torch

FEATURE_SPEC={'width':32,'base_prefix_width':173,'hand_order':('left','right'),
    'per_hand_order':('fixed_capture_position_delta_xyz','relative_position_velocity_xyz',
        'cylinder_upright_axis_error_xyz','relative_axis_angular_velocity_xyz','digit_normal_force_thumb_index_middle'),
    'scales':{'position_m':.02,'velocity_m_s':.05,'axis_error_rad':.15,'angular_velocity_rad_s':.50,'normal_force_N':5.},
    'finite_clip':(-5.,5.),'normal_force_clip':(0.,5.),
    'guard_bits':('carry_guard_paused','carry_guard_rebaseline'),
    'non_carry':'all32 exact zero','normal_force_semantics':'assigned fingertip normal magnitude only; not total force or friction',
    'measurement':'current sensors and fixed initial grasp capture; no future/reference features'}


def payload_feedback_values(env,*,skill_view=None):
    """Return[N,32]; a carry view never changes the active skill or physics."""
    root=env.scene['robot'].data.root_pos_w
    # Inactive actor views are unused and remain zero. In particular, a
    # hypothetical carry view must not advance filters while Pick/Place runs.
    if env.cfg.skill_name!='carry' or (env.cfg.skill_name if skill_view is None else skill_view)!='carry':
        return root.new_zeros((env.num_envs,32))
    measure=getattr(getattr(env,'fast_controller',None),'measure_object_feedback',None)
    if measure is None:
        # ObservationManager inspects term shapes before the controller is
        # constructed. Real Carry rollout must use the measured contract.
        if not hasattr(env,'fast_controller'):return root.new_zeros((env.num_envs,32))
        raise ValueError('Carry payload observations require measured object-feedback API')
    metric=measure()
    keys=('capture_position_error_m','relative_linear_velocity_palm_m_s',
        'upright_axis_error_palm_rad','relative_axis_angular_velocity_palm_rad_s','digit_normal_magnitudes_N')
    scales=(.02,.05,.15,.50,5.)
    values=[]
    for key,scale in zip(keys,scales):
        value=metric[key]
        if value.shape!=(env.num_envs,2,3):raise ValueError(f'{key} must have shape[num_envs,2,3]')
        value=torch.nan_to_num(value/scale,nan=0.,posinf=5.,neginf=-5.)
        values.append(value.clamp(0. if key=='digit_normal_magnitudes_N' else -5.,5.))
    per_hand=torch.cat(values,-1).reshape(env.num_envs,30)
    state=getattr(env,'_fast_state',{})
    bits=[state.get(name,torch.zeros(env.num_envs,dtype=torch.bool,device=root.device)).to(root.dtype)
        for name in FEATURE_SPEC['guard_bits']]
    result=torch.cat((per_hand,torch.stack(bits,-1)),-1)
    if result.shape!=(env.num_envs,32) or not torch.isfinite(result).all():
        raise ValueError('Invalid append-only payload observation')
    return result


def observe_payload_feedback(env):return payload_feedback_values(env)
