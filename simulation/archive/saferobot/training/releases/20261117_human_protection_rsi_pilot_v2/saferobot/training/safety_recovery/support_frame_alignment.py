"""Bounded joint-space torso alignment; no root/state writes or altered drives."""
import math
import torch


def table_facing_waist_target(root_quat_w):
    w,x,y,z=root_quat_w.unbind(-1)
    yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    error=-math.pi-yaw
    return torch.atan2(torch.sin(error),torch.cos(error)).clamp(-1.20,1.20)


def table_facing_walk_yaw(root_quat_w,measured_yaw_rate):
    """AGILE velocity command, with waist neutral and no root-state writes."""
    w,x,y,z=root_quat_w.unbind(-1)
    yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    error=-math.pi-yaw
    error=torch.atan2(torch.sin(error),torch.cos(error))
    return (error-.4*measured_yaw_rate).clamp(-.60,.60)
