"""Pure default-off shaping for a new smooth-release task family.

Returns unweighted reach/support terms plus running time cost per second.
Caller retains coefficients (2, 2), dt scaling, +100 success and -80 failure.
"""
import torch


def release_phase_reward(palm_error, support_force, palm_z_local, root_z_local,
                         palm_root_norm, stage, *, table_top, enabled=False):
    """Inputs are measured tensors: hand values [N,2], root Z/stage [N].

    Finite forces/errors/norms must be nonnegative. No physics, phase state,
    terminal gate or optimizer is modified. Disabled arithmetic is exact legacy.
    """
    reach = torch.exp(-8 * palm_error).sum(-1)
    support = (support_force / 50.).clamp(0, 1).sum(-1)
    if not enabled:
        return reach, support, torch.zeros_like(reach)
    tensors = (palm_error, support_force, palm_z_local, root_z_local, palm_root_norm)
    if any(not torch.isfinite(value).all() for value in tensors):
        raise ValueError('Measured reward inputs must be finite')
    if any((value < 0).any() for value in (palm_error, support_force, palm_root_norm)):
        raise ValueError('Distance/error/force inputs must be nonnegative')
    if not torch.isfinite(torch.as_tensor(table_top)).all():
        raise ValueError('Table height must be finite')
    if stage.dtype not in (torch.int32, torch.int64) or ((stage < 0) | (stage > 2)).any():
        raise ValueError('Stage must be integer 0, 1 or 2')
    lift_error = (table_top + .17 - palm_z_local).clamp_min(0)
    natural_error = ((palm_z_local - root_z_local[:, None] + .12).clamp_min(0)
                     + (palm_root_norm - .4).clamp_min(0))
    reach = torch.where(stage == 1, torch.exp(-8 * lift_error).sum(-1), reach)
    reach = torch.where(stage == 2, torch.exp(-8 * natural_error).sum(-1), reach)
    support = torch.where(stage > 0, torch.exp(-support_force / 20.).sum(-1), support)
    # 2*reach<=4, upright<=1, stable<=1, 2*support<=4,
    # 2*release<=2, 3*clamp(standing_s,max=2)<=6: total <=18/s.
    return reach, support, torch.full_like(reach, 18.)
