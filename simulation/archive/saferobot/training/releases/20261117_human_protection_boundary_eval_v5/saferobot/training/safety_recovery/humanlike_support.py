"""Continuous approach orientation weighting; normal motor targets only.

This candidate changes the Cartesian task metric, not measured contacts or
joint/force limits. It carries no state and introduces no trajectory replay.
"""
import torch


def continuous_support_task(jacobian, pos_step, rot_step, edge_margin_m,
                            active, original_task):
    """Blend small early wrist alignment into the original near-table weight.

    edge_margin_m is native palm X minus the table right edge. Positive means
    outside. Keep the outside orientation task small; use the original .30
    weight only after the native palm has advanced 6cm inside the tabletop.
    Inactive lift/retraction samples keep the previous task exactly.
    """
    weighted, error, weight = (value.clone() for value in original_task)
    fraction = (1. - edge_margin_m / .12).clamp(0., 1.)
    blend = fraction.square() * (3. - 2. * fraction)
    inside_fraction = ((-edge_margin_m - .012) / .048).clamp(0., 1.)
    inside_blend = inside_fraction.square() * (3. - 2. * inside_fraction)
    approach_weight = .015 + .065 * blend + .22 * inside_blend
    weight = torch.where(active, approach_weight, weight)
    weighted[active, 3:] = jacobian[active, 3:] * weight[active, None, None]
    error[active, 3:] = rot_step[active] * weight[active, None]
    return weighted, error, weight
