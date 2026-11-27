"""Measured tabletop load selection for the user-selected recovery task.

This changes no force, pose, contact threshold or duration. The caller still
requires continuous real support history, unloaded natural arms and standing.
"""


def measured_support(force, *, adaptive=False):
    loaded = force > 12.
    return loaded.any(-1) if adaptive else loaded.all(-1)


def update_support_history(force, duration, seen, dt):
    """Same-hand continuous loading; alternating hands cannot pool duration."""
    import torch
    duration.copy_(torch.where(force > 12., duration + dt, 0.))
    seen |= duration >= .12-1.e-6
    return seen.any(-1)
