"""Pure task-space weighting for the default-off support approach candidate."""
import torch


def weighted_support_task(jacobian, pos_step, rot_step, outside, retract, *, enabled=False):
    # Preserve the previous arithmetic exactly when disabled.
    weighted = jacobian.clone()
    weighted[:, 3:] *= .30
    angular = rot_step * .30
    suppressed = outside & ~retract if enabled else torch.zeros_like(outside)
    if enabled:
        weighted[suppressed, 3:] = 0.
        angular = angular.clone()
        angular[suppressed] = 0.
    error = torch.cat((pos_step, angular), dim=-1)
    rot_weight = torch.full(outside.shape, .30, device=jacobian.device, dtype=jacobian.dtype)
    rot_weight[suppressed] = 0.
    return weighted, error, rot_weight
