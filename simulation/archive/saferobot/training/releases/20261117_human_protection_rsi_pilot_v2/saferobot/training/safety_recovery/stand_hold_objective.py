"""Measured recovery objective for the explicit support-and-stand task.

The human, chair and robot dynamics are unchanged.  Completion requires real
table support history, unloaded hands, bilateral foot support and two seconds
of measured standing in the environment; there is no commanded pose success.
"""
import math
import torch


def standing_gate(*, root_height, torso_up, linear_speed, angular_speed,
                  foot_force, hand_force, support_seen, hold_active,
                  floor_speed, unsafe_seen):
    return ((root_height > .70) & (root_height < .88)
            & (torso_up > math.cos(math.radians(10)))
            & (linear_speed < .08) & (angular_speed < .20)
            & (foot_force > 20.).all(-1) & (hand_force < 8.).all(-1)
            & support_seen & hold_active & (floor_speed < .03) & ~unsafe_seen)


def support_stand_shaping(palm_error, table_force, root_height, support_seen):
    reach = torch.exp(-8 * palm_error).sum(-1)
    support = (table_force / 50.).clamp(0, 1).sum(-1)
    # After genuine tabletop loading, reward upright foot-supported recovery
    # rather than pulling the hands back toward the contact targets forever.
    reach = torch.where(support_seen, 2 * torch.exp(-8 * (root_height - .76).abs()), reach)
    support = torch.where(support_seen, torch.exp(-table_force / 20.).sum(-1), support)
    return reach, support, torch.full_like(reach, 18.)
