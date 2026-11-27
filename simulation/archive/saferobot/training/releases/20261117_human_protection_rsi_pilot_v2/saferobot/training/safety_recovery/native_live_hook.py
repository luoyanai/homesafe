"""Post-step live handoff after the ENTIRE proven original49s native prefix."""
import os,json,hashlib,time,threading
from pathlib import Path

def install(preview,Capture):
    original_init=Capture.__init__
    def init(capture,raw,args,report,writer=None,font=None):
        original_reset=raw._reset_idx;original_command=raw.right_controller.command;original_apply=raw.action_manager.apply_action;original_step=raw.step
        original_init(capture,raw,args,report,writer,font)
        capture.safety_started=False
        def step(action):
            result=original_step(action)
            if not capture.safety_started and raw.common_step_counter>=2450:
                capture.safety_started=True
                # The49s state is LIVE. No reset, clock jump, state restore or extra physics step.
                raw.step=original_step;raw._reset_idx=original_reset
                raw.right_controller.command=original_command;raw.action_manager.apply_action=original_apply
                raw.termination_manager.compute=capture.original
                import torch
                with torch.inference_mode(False), torch.enable_grad():
                    learn_live(raw,args,capture)
                capture.completed[0]=1
            return result
        raw.step=step
    Capture.__init__=init

def learn_live(raw,args,capture):
    import torch,traceback
    from .native_scene import setup_native_views
    from .native_runtime import NativeSafetyRuntime
    from .native_control_bridge import NativeControlBridge
    from .natural_prefix import _load_walk_actor
    from .train import runner_config,initialize_actor
    from single_bottle.loaded_walk_ppo import LoadedWalkMaskedPPO
    import rsl_rl.runners.on_policy_runner as rm
    rm.PPO=LoadedWalkMaskedPPO
    out=args.output_dir/'safety_learning';out.mkdir()
    report=dict(status='live_handoff',actor_updates=0,critic_only_updates=0,original_prefix_steps=int(raw.common_step_counter),num_envs=raw.num_envs,learner_device='cuda:0',physics_device=raw.device,full_safety_success=False)
    def save(): (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n')
    before={'robot_root':raw.scene['robot'].root_physx_view.get_root_transforms().clone(),'robot_q':raw.scene['robot'].root_physx_view.get_dof_positions().clone(),'robot_qd':raw.scene['robot'].root_physx_view.get_dof_velocities().clone(),'bottle':raw.scene['bottle_right'].root_physx_view.get_transforms().clone()}
    try:
        setup_native_views(raw,None,False)
        # Register native readback handles on existing live bodies only.
        for obj in [raw.scene['safety_human'],raw.scene['safety_chair'],*raw.safety_contact_channels.sensors.values()]:
            obj._initialize_callback(None)
            if not obj.is_initialized:raise RuntimeError('Readback view failed initialization')
            obj.update(raw.physics_dt)
        # Preserve actual human finite-drive state already reached by original49s.
        turn=capture.human_turn
        if turn is not None:
            # Original attention remains authority, same current physical state.
            class LiveAttention:
                def before_physics(self,*a,**kw):return turn.before_physics(allow_attention=True)
                def reset(self,ids):pass
            live_attention=LiveAttention()
        else:live_attention=None
        runtime=NativeSafetyRuntime(raw,out,True,1.,human_attention=live_attention)
        policy,_=_load_walk_actor(raw.device);bridge=NativeControlBridge(raw,policy,runtime)
        if not runtime.ready_to_handoff().all():raise RuntimeError('Original49s does not meet real held-near-floor handoff')
        after={'robot_root':raw.scene['robot'].root_physx_view.get_root_transforms(),'robot_q':raw.scene['robot'].root_physx_view.get_dof_positions(),'robot_qd':raw.scene['robot'].root_physx_view.get_dof_velocities(),'bottle':raw.scene['bottle_right'].root_physx_view.get_transforms()}
        if any(not torch.equal(v,after[k]) for k,v in before.items()):raise RuntimeError('View creation modified live physical state')
        ids=torch.arange(raw.num_envs,device=raw.device);runtime.on_handoff(ids);bridge.active[ids]=True
        report.update(physical_state_unchanged_at_handoff=True,status='training',handoffs=bridge.handoff_count+1)
        config=runner_config();config['save_interval']=5
        runner=rm.OnPolicyRunner(bridge,config,log_dir=str(out),device='cuda:0');runner.logger_type='tensorboard';initialize_actor(runner.alg.policy)
        initial={k:v.detach().cpu().clone() for k,v in runner.alg.policy.actor.state_dict().items()}
        oldstep=runner.alg.optimizer.step
        def optimizer(*a,**kw):
            gs=[p.grad for p in runner.alg._actor_parameters if p.grad is not None]
            norm=sum(float(g.square().sum()) for g in gs)**.5
            if gs and not all(torch.isfinite(g).all() for g in gs):raise RuntimeError('Nonfiniteactorgrad')
            r=oldstep(*a,**kw);report['actor_updates' if gs else 'critic_only_updates']+=1;report['peak_actor_gradient']=max(norm,report.get('peak_actor_gradient',0));save();return r
        runner.alg.optimizer.step=optimizer
        runner.save(str(out/'model_initial.pt'))
        trace=open(out/'physical_trace.jsonl','w');bstep=bridge.step
        def traced(actions):
            r=bstep(actions.to(raw.device))
            for row in runtime.last_physical_trace:trace.write(json.dumps(row)+'\n')
            trace.flush();report['episodes']=dict(runtime.archive_episode_counts);report['actual_actor_samples']=report.get('actual_actor_samples',0)+int(r[-1]['loaded_walk_actor_mask'].sum());return r
        bridge.step=traced
        save();runner.learn(num_learning_iterations=int(os.environ.get('SAFETY_LIVE_UPDATES','5')),init_at_random_ep_len=False)
        runner.save(str(out/'model_final.pt'));trace.close()
        report.update(status='bounded_training_completed',actor_delta_l2=sum(float((v.detach().cpu()-initial[k]).square().sum()) for k,v in runner.alg.policy.actor.state_dict().items())**.5)
        if report['actor_updates']==0 or report['actor_delta_l2']==0:raise RuntimeError('No actual safety actor learning')
    except BaseException as e:
        report.update(status='failed',error=repr(e),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        save()
        # Original recording cleanup cannot alter this saved training outcome.
        timer=threading.Timer(5,lambda:os._exit(1 if report['status']=='failed' else 0));timer.daemon=True;timer.start()
        print('LIVE_SAFETY_RESULT',json.dumps(report),flush=True)
