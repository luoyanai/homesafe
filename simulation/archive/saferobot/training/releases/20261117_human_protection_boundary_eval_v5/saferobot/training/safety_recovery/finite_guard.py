"""Fail closed on physical/rollout numerical corruption; never sanitize tensors."""
import json
from pathlib import Path
import torch


class FiniteGuard:
    def __init__(self,env,output):self.env=env;self.path=Path(output)/'numerical_failure.json'
    def fail(self,stage,fields,invalid_ids=None):
        detail=dict(stage=stage,fields=fields,invalid_env_ids=invalid_ids,
            training_aborted=True,polluted_rollout_reused=False,nan_to_num_used=False)
        self.path.write_text(json.dumps(detail,indent=2)+'\n')
        raise RuntimeError('Numerical guard: '+stage+'; see '+str(self.path))
    def check(self,stage,values):
        bad=[]
        for name,value in values.items():
            if isinstance(value,torch.Tensor) and not bool(torch.isfinite(value).all()):
                bad.append(dict(name=name,shape=list(value.shape),nonfinite_count=int((~torch.isfinite(value)).sum())))
        if bad:self.fail(stage,bad)
    def install_physics(self):
        original=self.env._get_dones
        def dones():
            e=self.env;d=e.robot.data
            values={'robot_root':d.root_state_w,'joint_pos':d.joint_pos,'joint_vel':d.joint_vel}
            if hasattr(e,'dynamics'):values['human']=e.dynamics.data.object_state_w
            if hasattr(e,'chair'):values.update(chair_root=e.chair.data.root_state_w,chair_q=e.chair.data.joint_pos,chair_qd=e.chair.data.joint_vel)
            for name,obj in e.bottles.items():values['bottle_'+name]=obj.data.root_state_w
            bad=torch.zeros(e.num_envs,dtype=torch.bool,device=e.device);fields=[]
            for name,value in values.items():
                valid=torch.isfinite(value).flatten(1).all(-1);bad|=~valid
                if not bool(valid.all()):fields.append(dict(name=name,env_ids=(~valid).nonzero().flatten().cpu().tolist()))
            if bool(bad.any()):
                ids=bad.nonzero().flatten();details=ids.cpu().tolist()
                # Record BEFORE resetting; this rollout is aborted even if reset succeeds.
                self.path.write_text(json.dumps(dict(stage='physical_pretermination',fields=fields,invalid_env_ids=details,training_aborted=True))+'\n')
                e.success[ids]=False;e.failure[ids]=True
                e._reset_idx(ids)
                self.fail('physical_pretermination',fields,details)
            return original()
        self.env._get_dones=dones
    def install_collection(self,wrapped):
        original=wrapped.step
        def step(actions):
            self.check('sampled_action',{'actions':actions})
            result=original(actions)
            self.check('collected_transition',{'observation':result[0],'reward':result[1]})
            return result
        wrapped.step=step
    def install_ppo(self,algorithm):
        original_returns=algorithm.compute_returns;original_update=algorithm.update
        def storage(stage):
            self.check(stage,{k:v for k,v in vars(algorithm.storage).items() if isinstance(v,torch.Tensor)})
            self.check(stage+'_model',dict(algorithm.policy.named_parameters()))
        def returns(*args,**kwargs):
            storage('before_GAE');result=original_returns(*args,**kwargs);storage('after_GAE');return result
        def update(*args,**kwargs):
            storage('before_PPO');return original_update(*args,**kwargs)
        algorithm.compute_returns=returns;algorithm.update=update
