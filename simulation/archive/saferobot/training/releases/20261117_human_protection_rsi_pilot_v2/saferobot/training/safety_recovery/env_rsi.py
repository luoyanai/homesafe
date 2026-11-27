"""Reset-only RSI integration for SafetyRecoveryEnv; no Kit import/creation.

Canonical means original49s observable cold initialization, not a native warm
start. The stateless teacher has only raw12 recurrent input, not a hidden RNN.
Capture is limited to native early samples; no terminal-state-only curriculum.
"""
from __future__ import annotations
import torch
from .rsi_runtime import EpisodeRSIRuntime


class SafetyRSIAdapter:
    TIMES = (.25, .50, .75, 1.)
    CONTROL = ('start_target','targets','actions','previous_actions','teacher_raw',
        'clock','support_time','stand_time','support_seen','release_seen','unsafe_seen',
        'success','failure','fall_seen','peak_human','peak_bottle_human',
        'human_impulse','bottle_human_impulse','peak_support','target_palm','target_quat','leg_residual_command',
        'recovery_stage','recovery_stable_s','recovery_clear_s','recovery_bimanual_s','recovery_support_seen','recovery_bimanual_seen','recovery_height_command','arm_nominal_reference','recovery_angular_unstable_s','recovery_brace_seen','recovery_rest_seen','recovery_rest_arm_reference','table_hand_duration','table_hand_seen','adaptive_support_seen')

    def __init__(self, env):
        self.env = env
        self.runtime = None
        self.selected = {}
        self.sample_index = {}
        self._reset_open = False
        self.prepare()

    def prepare(self):
        if self.runtime is not None:
            return self
        e=self.env
        self.enabled=bool(e.cfg.rsi_enabled and not e.cfg.evaluation_mode)
        self.tracked=set(range(min(32,e.num_envs)))
        if len(e.dynamic_names)!=16 or set(e.bottles)!={'left','right'}:
            raise ValueError('Expected original16dynamic human bodies and2bottles')
        if len(e.chair.joint_names)!=10 or len(e.robot.joint_names)!=43:
            raise ValueError('Native articulation DOF schema changed')
        self.control_names=tuple(k for k in self.CONTROL if hasattr(e,k))
        canonical=self._canonical()
        self.runtime=EpisodeRSIRuntime(canonical,training=self.enabled,
            seed=e.cfg.seed,early_window_s=1.2,max_candidates=4)
        return self

    def _controller_memory(self, i, *, canonical=False):
        result={}
        for name in ('stand_hold','settled_balance','recovery_controller'):
            obj=getattr(self.env,name,None)
            if obj is None:continue
            result[name]={k:(torch.zeros_like(v[i]) if canonical else v[i]).detach().cpu().clone()
                for k,v in vars(obj).items() if isinstance(v,torch.Tensor)
                and v.ndim and v.shape[0]==self.env.num_envs}
        return result

    def _tensor(self,x):
        return torch.as_tensor(x,dtype=self.env.robot.data.joint_pos.dtype).cpu().clone()

    def _canonical(self):
        e=self.env;r=e.reference;origin=self._tensor(r['source_origin_world_m'])
        def local(value):
            t=self._tensor(value);t[..., :3]-=origin;return t
        derived=e.chair_reset_adapter.derived;order=e.chair_reset_adapter.order
        controls={}
        for k in self.control_names:
            value=getattr(e,k)[0].detach().cpu().clone()
            if k in ('start_target','targets'):value=self._tensor(r['robot']['issued_position_target'])
            elif k=='arm_nominal_reference':value=torch.stack([self._tensor(r['robot']['q'])[ids.cpu()] for ids in e.arm_ids])
            elif k=='recovery_height_command':value.fill_(.70)
            elif k=='teacher_raw':value=self._tensor(r['teacher_history']['teacher_raw12_observed']).reshape(12)
            elif k not in ('target_palm','target_quat'):value.zero_()
            controls[k]=value
        return dict(robot_root=local(r['robot']['root13']),joint_pos=self._tensor(r['robot']['q']),
            joint_vel=self._tensor(r['robot']['qd']),position_target=controls['targets'].clone(),
            velocity_target=torch.zeros(43),effort_target=torch.zeros(43),
            previous_action=controls['previous_actions'].clone(),teacher_action=controls['teacher_raw'].clone(),
            teacher_history=controls['teacher_raw'].clone(),
            dynamic_bodies={n:local(r['rigid_bodies'][n]) for n in e.dynamic_names},
            bottles={side:local(r['rigid_bodies']['object/bottle_'+side]) for side in e.bottles},
            chair_root=local(derived['root13']),chair_q=self._tensor(derived['q'])[order],
            chair_qd=self._tensor(derived['qd'])[order],
            time=0.,task_flags=controls,human_attention=e.human_attention.get_state([0]),source_strength=float(e.difficulty[0]),
            controller_memory=self._controller_memory(0,canonical=True),
            episode_length=0,robot_joint_names=list(e.robot.joint_names),
            chair_joint_names=list(e.chair.joint_names))

    def _capture(self,i):
        e=self.env;d=e.robot.data;origin=e.scene.env_origins[i]
        def local(value):
            t=value.detach().clone();t[..., :3]-=origin;return t.cpu()
        controls={k:getattr(e,k)[i].detach().cpu().clone() for k in self.control_names}
        # This task only issues zero velocity/effort targets. Refuse silent drift.
        for k in ('joint_vel_target','joint_effort_target'):
            if not bool((getattr(d,k)[i]==0).all()):
                raise RuntimeError('Nonzero velocity/effort target outside RSI contract')
        return dict(robot_root=local(d.root_state_w[i]),joint_pos=d.joint_pos[i].detach().cpu().clone(),
            joint_vel=d.joint_vel[i].detach().cpu().clone(),position_target=d.joint_pos_target[i].detach().cpu().clone(),
            velocity_target=d.joint_vel_target[i].detach().cpu().clone(),effort_target=d.joint_effort_target[i].detach().cpu().clone(),
            previous_action=controls['previous_actions'].clone(),teacher_action=controls['teacher_raw'].clone(),
            teacher_history=controls['teacher_raw'].clone(),
            dynamic_bodies={n:local(e.dynamics.data.object_state_w[i,j]) for j,n in enumerate(e.dynamic_names)},
            bottles={s:local(o.data.root_state_w[i]) for s,o in e.bottles.items()},
            chair_root=local(e.chair.data.root_state_w[i]),chair_q=e.chair.data.joint_pos[i].detach().cpu().clone(),
            chair_qd=e.chair.data.joint_vel[i].detach().cpu().clone(),time=float(e.clock[i]),
            task_flags=controls,human_attention=e.human_attention.get_state([i]),source_strength=float(e.difficulty[i]),episode_length=int(e.episode_length_buf[i]),
            controller_memory=self._controller_memory(i),
            robot_joint_names=list(e.robot.joint_names),chair_joint_names=list(e.chair.joint_names))

    def after_measure(self):
        if not self.enabled:return
        e=self.env
        for i in self.tracked:
            episode=self.runtime.pending.get(i)
            if episode is None:continue
            # Accumulate EVERY step, including after the capture window.
            episode['collision'] |= bool(e.unsafe_seen[i] or e.human_force[i]>0 or e.bottle_human_force[i]>0)
            valid=bool(torch.isfinite(e.robot.data.joint_pos[i]).all())
            episode['valid'] &= valid
            k=self.sample_index[i];t=float(e.clock[i])
            if k>=len(self.TIMES) or t+1.e-6<self.TIMES[k]:continue
            self.sample_index[i]=k+1
            if t>1.2:continue
            state=self._capture(i);base=self.runtime.bank.canonical
            distance=max(float((state['robot_root'][:3]-base['robot_root'][:3]).norm()),
                float((state['joint_pos']-base['joint_pos']).square().mean().sqrt()))
            self.runtime.observe(i,state,elapsed_s=t,distance=distance,
                human_contact=episode['collision'],valid=valid)

    def before_reset(self,ids):
        """Call at very start of reset, before success/flags or physics are cleared."""
        if self._reset_open:raise RuntimeError('Unfinished prior RSI reset')
        self._reset_open=True
        e=self.env;ids=torch.as_tensor(ids).flatten().cpu().tolist();self.selected={}
        self.runtime.stats['canonical_resets'] += len(ids)
        if not self.enabled:return
        for i in ids:
            if i in self.runtime.pending:
                self.runtime.finish_episode(i,standing_recovered=bool(e.success[i] and not e.failure[i]),
                    low_impact_fall=bool(e.fall_seen[i]),
                    human_contact=bool(e.unsafe_seen[i]),valid=bool(torch.isfinite(e.robot.data.joint_pos[i]).all()))
        bank=self.runtime.bank
        if not bank.entries:return  # No4096 canonical CPU dictionary copies.
        # At most half the reset batch may use bank states; remainder is exact49s.
        order=torch.randperm(len(ids),generator=bank.generator)[:len(ids)//2].tolist()
        for j in order:
            index=int(torch.randint(len(bank.entries),(1,),generator=bank.generator))
            key,state=bank.entries[index]
            self.selected[ids[j]]=(key,bank._copy(state))
        self.runtime.stats['canonical_resets'] -= len(self.selected)

    def after_canonical_reset(self,ids):
        """ONLY inside _reset_idx, after canonical writes and control initialization."""
        if not self._reset_open:raise RuntimeError('RSI writes require before_reset boundary')
        e=self.env;ids=torch.as_tensor(ids,device=e.device,dtype=torch.long).flatten()
        selected=[int(i) for i in ids.cpu().tolist() if int(i) in self.selected]
        if selected:
            batch=torch.tensor(selected,device=e.device,dtype=torch.long)
            states=[self.selected[i][1] for i in selected]
            if any(abs(float(e.difficulty[i])-s['source_strength'])>1.e-6 for i,s in zip(selected,states)):
                raise ValueError('RSI source strength differs from reset disturbance strength')
            def stack(key):return torch.stack([s[key] for s in states]).to(e.device)
            def world(key):
                value=stack(key);value[:,:3]+=e.scene.env_origins[batch];return value
            e.robot.write_root_state_to_sim(world('robot_root'),batch)
            e.robot.write_joint_state_to_sim(stack('joint_pos'),stack('joint_vel'),env_ids=batch)
            e.chair.write_root_state_to_sim(world('chair_root'),batch)
            e.chair.write_joint_state_to_sim(stack('chair_q'),stack('chair_qd'),env_ids=batch)
            humans=torch.stack([torch.stack([s['dynamic_bodies'][n] for n in e.dynamic_names]) for s in states]).to(e.device)
            humans[:,:,:3]+=e.scene.env_origins[batch,None,:]
            e.dynamics.write_object_state_to_sim(humans,env_ids=batch)
            for side,obj in e.bottles.items():
                value=torch.stack([s['bottles'][side] for s in states]).to(e.device)
                value[:,:3]+=e.scene.env_origins[batch];obj.write_root_state_to_sim(value,batch)
            for i,state in zip(selected,states):e.human_attention.restore(state['human_attention'],ids=[i])
            for name,fields in states[0]['controller_memory'].items():
                for field in fields:
                    getattr(getattr(e,name),field)[batch]=torch.stack([s['controller_memory'][name][field] for s in states]).to(e.device)
            for k in self.control_names:
                getattr(e,k)[batch]=torch.stack([s['task_flags'][k] for s in states]).to(e.device)
            e.episode_length_buf[batch]=torch.tensor([s['episode_length'] for s in states],device=e.device)
            e.robot.set_joint_position_target(stack('position_target'),env_ids=batch)
            e.robot.set_joint_velocity_target(stack('velocity_target'),env_ids=batch)
            e.robot.set_joint_effort_target(stack('effort_target'),env_ids=batch)
            # Difficulty intentionally remains the NEW reset's curriculum value.
            e.last_floor_values[batch.cpu()]=float('nan');e.measure_tick=-1
        self.runtime.stats['bank_resets'] += len(selected)
        self.selected={}
        self._reset_open=False
        if self.enabled:
            for i in ids.cpu().tolist():
                if i in self.tracked:
                    self.runtime.begin_episode(i)
                    t=float(e.clock[i]);self.sample_index[i]=sum(t>=v-1.e-6 for v in self.TIMES)

    def state_dict(self):
        return self.runtime.state_dict()

    def load_state_dict(self,state):
        self.runtime.load_state_dict(state)
