"""Optional policy-replayed RSI. No physics setters or implicit admission.

Default bank is empty. Caller supplies current301 observations to override_actions
and calls observe_outcomes each post-physics step BEFORE reset. Only independently
audited complete standing recovery checkpoints may be registered.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import torch
from .policy_reference_bank import PolicyReferenceBank


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReferencePolicyRuntime:
    def __init__(self, env_source_path, source_sha256, num_envs, *, device='cpu',
                 training=True, seed=191):
        self.env_source_path=Path(env_source_path)
        self.env_source_sha=sha(self.env_source_path)
        self.num_envs=int(num_envs);self.device=torch.device(device)
        self.bank=PolicyReferenceBank(source_sha256,training=training,seed=seed)
        self.registry={};self.models={};self.pending={}
        self.last_reference_mask=torch.zeros(num_envs,dtype=torch.bool,device=self.device)

    def register(self,checkpoint_path,audit):
        """Audit contract: measured_complete_episode/standing_recovered=True,
        unsafe=False, evaluation_complete=True, checkpoint_sha256/source_sha256,
        env_source_sha256, episode_id; no admission based on training reward alone.
        """
        if (not self.bank.training or not audit.get('evaluation_complete')
                or not audit.get('measured_complete_episode')
                or not audit.get('standing_recovered') or audit.get('unsafe',True)
                or audit.get('low_impact_fall',False) or audit.get('heldout',False)):
            return False
        path=Path(checkpoint_path).resolve();digest=sha(path)
        if digest!=audit.get('checkpoint_sha256') or audit.get('env_source_sha256')!=self.env_source_sha:
            raise ValueError('Independent audit checkpoint/source mismatch')
        if audit.get('source_sha256')!=self.bank.source_sha256:
            raise ValueError('Recipe source mismatch')
        self._load(path,digest)
        admitted=False
        for stop in (.25,.5,.75,1.):
            admitted |= self.bank.admit(f"{audit['episode_id']}:{stop}",checkpoint_sha256=digest,
                stop_elapsed_s=stop,source_sha256=self.bank.source_sha256,
                measured_complete_episode=True,standing_recovered=True,unsafe=False)
        self.registry[digest]=dict(path=str(path),audit=dict(audit))
        return admitted

    def _load(self,path,digest):
        if sha(path)!=digest or sha(self.env_source_path)!=self.env_source_sha:
            raise ValueError('Frozen reference/source changed')
        checkpoint=torch.load(path,map_location=self.device,weights_only=False)
        metadata=checkpoint['infos']['metadata']
        source=metadata['source']
        if (metadata.get('actions')!=43 or metadata.get('observations')!=301
                or source.get('safety_recovery/env.py')!=self.env_source_sha):
            raise ValueError('Reference dimensions or env source incompatible')
        if 'obs_norm_state_dict' not in checkpoint:
            raise ValueError('Reference observation normalizer missing')
        from rsl_rl.modules import ActorCritic,EmpiricalNormalization
        policy=ActorCritic(301,301,43,actor_hidden_dims=[256,256,128],
            critic_hidden_dims=[256,256,128],activation='elu',init_noise_std=.1)
        policy.load_state_dict(checkpoint['model_state_dict'],strict=True)
        normalizer=EmpiricalNormalization(shape=[301],until=1.e8)
        normalizer.load_state_dict(checkpoint['obs_norm_state_dict'],strict=True)
        policy.to(self.device).eval();normalizer.to(self.device).eval()
        for parameter in policy.parameters():parameter.requires_grad_(False)
        self.models[digest]=(policy,normalizer)

    def reset(self,ids):
        ids=torch.as_tensor(ids).flatten().cpu().tolist()
        if not self.bank.entries:
            for i in ids:self.pending.pop(i,None)
            self.last_reference_mask[ids]=False
            return []
        recipes=self.bank.sample(len(ids))
        for i,recipe in zip(ids,recipes):
            self.pending[i]=dict(recipe=recipe,unsafe=False,started=False,complete=False)
        self.last_reference_mask[ids]=False
        return recipes

    def override_actions(self,actions,clock,safety_phase,observations=None):
        """clock is elapsed SAFETY-phase time (zero at49s handover).
        safety_phase is decision-before-step bool[N], never a post-reset mask.
        Caller freezes original delivery during ~49s natural prefix separately.
        """
        if actions.shape!=(self.num_envs,43) or safety_phase.shape!=(self.num_envs,):
            raise ValueError('Action/mask dimension mismatch')
        actual=actions.clone();actor_mask=safety_phase.detach().bool().clone()
        self.last_reference_mask.zero_()
        groups={}
        for i,row in self.pending.items():
            recipe=row['recipe']
            if recipe['kind']=='canonical_natural_prefix' or row['complete']:continue
            if bool(safety_phase[i]):
                if float(clock[i])>=recipe['stop_elapsed_s']:
                    # Count execution ONLY post-step via observe_outcomes, not here.
                    if not row['complete']:raise RuntimeError('Missing post-physics replay outcome observation')
                row['started']=True
                actor_mask[i]=False;self.last_reference_mask[i]=True
                groups.setdefault(recipe['checkpoint_sha256'],[]).append(i)
        if groups and (observations is None or observations.shape!=(self.num_envs,301)):
            raise ValueError('Frozen reference needs actual301 observations')
        with torch.inference_mode():
            for digest,ids in groups.items():
                if digest not in self.models:
                    self._load(self.registry[digest]['path'],digest)
                policy,norm=self.models[digest]
                obs=observations[ids].to(self.device)
                value=policy.act_inference(norm(obs)).clamp(-1,1)
                actual[ids]=value.to(actual.device)
        return actual,actor_mask

    def observe_outcomes(self,clock,unsafe):
        """Call every post-physics step, before any auto-reset clears unsafe flags."""
        for i,row in self.pending.items():
            row['unsafe'] |= bool(unsafe[i])
            if row['started'] and not row['complete'] and float(clock[i])>=row['recipe']['stop_elapsed_s']:
                row['complete']=True
                self.bank.mark_executed(row['recipe'],checkpoint_hash_verified=True,
                    physically_replayed=True,reached_stop=True,unsafe=row['unsafe'])

    def state_dict(self):
        import copy
        return dict(schema='reference_policy_runtime.v1',env_source_sha=self.env_source_sha,
            bank=self.bank.state_dict(),registry=copy.deepcopy(self.registry),physical_replay_restored=False)

    def load_state_dict(self,state):
        if state['schema']!='reference_policy_runtime.v1' or state['env_source_sha']!=self.env_source_sha:
            raise ValueError('Reference runtime source/schema mismatch')
        for digest,row in state['registry'].items():self._load(row['path'],digest)
        self.registry=dict(state['registry']);self.bank.load_state_dict(state['bank'])
        self.pending={};self.last_reference_mask.zero_()
