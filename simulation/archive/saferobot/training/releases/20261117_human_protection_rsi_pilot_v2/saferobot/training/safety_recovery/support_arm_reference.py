"""Joint-limit-aware Cartesian reference integration, through normal motors."""
import torch


def advance_arm_reference(jacobian,error,reference,actual,low,high,*,damping=.06):
    # Preserve original .06rad/control arm step and limit tracking windup to
    # .06rad. A saturated wrist must not consume the remaining shoulder task.
    lower=torch.maximum(low-reference,torch.full_like(reference,-.06))
    upper=torch.minimum(high-reference,torch.full_like(reference,.06))
    step=torch.zeros_like(reference);free=torch.ones_like(reference,dtype=torch.bool)
    eye=torch.eye(jacobian.shape[-2],device=jacobian.device,dtype=jacobian.dtype)
    for _ in range(7):
        j=jacobian*free[:,None,:]
        residual=error-torch.bmm(jacobian,step[:,:,None]).squeeze(-1)
        correction=torch.bmm(j.transpose(1,2),torch.linalg.solve(j@j.transpose(1,2)+damping*damping*eye,residual[:,:,None])).squeeze(-1)
        proposed=step+correction
        limited=torch.maximum(torch.minimum(proposed,upper),lower)
        free &= (proposed>=lower-1.e-7)&(proposed<=upper+1.e-7)
        step=limited
    candidate=reference+step
    candidate=torch.maximum(torch.minimum(candidate,actual+.06),actual-.06)
    return torch.maximum(torch.minimum(candidate,high),low)


def advance_applied_arm_reference(jacobian,error,reference,actual,low,high,
                                  actuator_offset,*,damping=.06):
    """Bound the eventual motor target, including its learned offset.

    Memory remains nominal. No gain, torque, joint range, or step bound is
    increased. The caller still adds the actual learned offset afterwards.
    """
    return advance_arm_reference(jacobian,error,reference,
        actual-actuator_offset,low-actuator_offset,high-actuator_offset,
        damping=damping)
