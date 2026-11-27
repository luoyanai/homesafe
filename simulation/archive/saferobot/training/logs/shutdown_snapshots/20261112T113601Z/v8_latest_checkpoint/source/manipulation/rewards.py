"""Dense bimanual shaping and strict success predicates, independent of envcfg.

    Tensor bottle/hand ordering is [left,right]. Contact inputs MUST come from
    fingertip sensors filtered to that hand's assigned bottle, not net floor or
    robot contact forces. Distance alone never counts as a successful grasp.
"""
from __future__ import annotations
import torch
from .observations import quat_apply_wxyz


def assigned_bottle_grasp_flags(finger_forces, threshold_n=.25):
    """(N,2,3,3) forces [thumb,index,middle] -> (N,2) opposing contact flags."""
    touching=torch.linalg.vector_norm(finger_forces,dim=-1)>threshold_n
    return touching[...,0] & (touching[...,1] | touching[...,2])


def dual_reach_reward(grasp_pos_w,bottle_pos_w,std=.08):
    distance=torch.linalg.vector_norm(grasp_pos_w-bottle_pos_w,dim=-1)
    return torch.exp(-distance.square()/(std*std)).mean(dim=-1)


def dual_lift_reward(bottle_pos_w,initial_bottle_z,target_lift=.15):
    lift=(bottle_pos_w[...,2]-initial_bottle_z)/target_lift
    return lift.clamp(0,1).mean(dim=-1)


def bottle_upright_reward(bottle_quat_wxyz):
    up=torch.zeros_like(bottle_quat_wxyz[...,:3]);up[...,2]=1
    vertical=quat_apply_wxyz(bottle_quat_wxyz,up)[...,2]
    return vertical.clamp(0,1).mean(dim=-1)


def dual_grasp_lift_reward(finger_forces,bottle_pos_w,initial_bottle_z,
                          minimum_lift=.06,threshold_n=.25):
    grasped=assigned_bottle_grasp_flags(finger_forces,threshold_n)
    lifted=bottle_pos_w[...,2]>initial_bottle_z+minimum_lift
    return (grasped & lifted).all(dim=-1).float()


def bottle_carry_reward(grasp_pos_w,bottle_pos_w,bottle_quat_wxyz,
                        finger_forces,desired_bottom_z=.94,half_height=.1075):
    retained=torch.exp(-torch.linalg.vector_norm(grasp_pos_w-bottle_pos_w,dim=-1).square()/.05**2)
    contact=assigned_bottle_grasp_flags(finger_forces).float()
    clearance=((bottle_pos_w[...,2]-half_height-desired_bottom_z)/.04+1).clamp(0,1)
    return (retained*contact*clearance).mean(dim=-1)*bottle_upright_reward(bottle_quat_wxyz)


def dual_place_reward(bottle_pos_w,goal_pos_w,std=.08):
    return torch.exp(-torch.linalg.vector_norm(bottle_pos_w-goal_pos_w,dim=-1).square()/std**2).mean(dim=-1)


def table_support_flags(support_forces_w,threshold_n=.5):
    """(N,2,3), filtered bottle-to-table forces; either sensor force sign is valid."""
    return support_forces_w[...,2].abs()>threshold_n


def dual_place_success(bottle_pos_w,bottle_quat_wxyz,bottle_lin_vel_w,
                        bottle_ang_vel_w,goal_pos_w,grasp_flags,table_contact_flags,
                        xy_tolerance=.07,z_tolerance=.025,
                        speed_tolerance=.04,angular_speed_tolerance=.3,
                        minimum_up_cos=.95):
    """Both bottles near table goals, upright, released and stationary.

    Hold this predicate for a task-defined number of control steps before ending
    an episode; a one-frame passing bottle is not a stable placement.
    """
    delta=bottle_pos_w-goal_pos_w
    nearby=(torch.linalg.vector_norm(delta[...,:2],dim=-1)<xy_tolerance) & (delta[...,2].abs()<z_tolerance)
    stationary=(torch.linalg.vector_norm(bottle_lin_vel_w,dim=-1)<speed_tolerance) & (torch.linalg.vector_norm(bottle_ang_vel_w,dim=-1)<angular_speed_tolerance)
    up=torch.zeros_like(bottle_pos_w);up[...,2]=1
    upright=quat_apply_wxyz(bottle_quat_wxyz,up)[...,2]>minimum_up_cos
    return (nearby & stationary & upright & ~grasp_flags & table_contact_flags).all(dim=-1)
