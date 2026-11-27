"""Batched Torch observations in the Isaac Lab 2.3 WXYZ convention."""
from __future__ import annotations
import torch


def quat_apply_wxyz(quaternion, vector):
    imaginary=quaternion[...,1:]
    uv=torch.linalg.cross(imaginary,vector,dim=-1)
    uuv=torch.linalg.cross(imaginary,uv,dim=-1)
    return vector+2*(quaternion[...,:1]*uv+uuv)


def quat_inverse_apply_wxyz(quaternion, vector):
    conjugate=torch.cat((quaternion[...,:1],-quaternion[...,1:]),dim=-1)
    return quat_apply_wxyz(conjugate,vector)


def relative_bottle_features(root_pos_w, root_quat_wxyz, grasp_pos_w,
                             bottle_pos_w, bottle_quat_wxyz,
                             bottle_lin_vel_w, goal_pos_w):
    """Return (N,30): two bottles, all vectors in the pelvis frame.

    Inputs with a hand/object axis use (N,2,...), ordered [left,right]. Features
    are bottle position, grasp-to-bottle error, bottle-to-goal error, bottle up
    direction, and linear velocity (six values each). Joint/phase/previous-action
    observations should be concatenated by the task config.
    """
    q=root_quat_wxyz[:,None,:]
    bottle_relative=quat_inverse_apply_wxyz(q,bottle_pos_w-root_pos_w[:,None,:])
    reach_error=quat_inverse_apply_wxyz(q,bottle_pos_w-grasp_pos_w)
    goal_error=quat_inverse_apply_wxyz(q,goal_pos_w-bottle_pos_w)
    up=torch.zeros_like(bottle_pos_w);up[...,2]=1
    bottle_up=quat_inverse_apply_wxyz(q,quat_apply_wxyz(bottle_quat_wxyz,up))
    velocity=quat_inverse_apply_wxyz(q,bottle_lin_vel_w)
    return torch.cat([value.flatten(start_dim=1) for value in
                      (bottle_relative,reach_error,goal_error,bottle_up,velocity)],dim=-1)
