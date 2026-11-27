#!/usr/bin/env python3
"""Bounded safety learning on original native ManagerBased execution, no cold restore."""
import argparse,json,hashlib,os,sys,time,threading,traceback
from pathlib import Path
TRAINING=Path(__file__).resolve().parents[1]
ORIGINAL=Path('/home/ly/saferobot/scene_variants/seated_delivery_v4_continuous/runs/continuous41_larger_water_contact_fall_hd/capture/source')
sys.path.insert(0,str(TRAINING));sys.path.insert(0,str(ORIGINAL))

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safety_state(runtime):
    # Persistent statistics/curriculum only. Physical clocks/flags are reset by
    # the ORIGINAL natural episode start, never restored into a new rollout.
    return dict(schema='native_safety_persistent.v1',difficulty=runtime.difficulty.detach().cpu().clone(),
        success_ema=runtime.success_ema,total_episodes=runtime.total_episodes,
        total_successes=runtime.total_successes,total_unsafe=runtime.total_unsafe,
        archive_episode_counts=dict(runtime.archive_episode_counts),
        physical_snapshot_restored=False)


def restore_safety_state(runtime,state):
    if state['schema']!='native_safety_persistent.v1' or state['difficulty'].shape!=runtime.difficulty.shape:
        raise ValueError('Strict safety state/env-count mismatch')
    runtime.difficulty.copy_(state['difficulty'].to(runtime.device))
    for key in ('success_ema','total_episodes','total_successes','total_unsafe'):
        setattr(runtime,key,state[key])
    runtime.archive_episode_counts=dict(state['archive_episode_counts'])


def validate_resume(checkpoint,metadata):
    required={'model_state_dict','optimizer_state_dict','obs_norm_state_dict',
              'privileged_obs_norm_state_dict','iter','infos'}
    info_required={'metadata','safety_state','torch_rng','cuda_rng','total_timesteps','total_time','native_report'}
    if (not required<=checkpoint.keys() or not isinstance(checkpoint.get('infos'),dict)
            or not info_required<=checkpoint['infos'].keys() or checkpoint['infos'].get('metadata')!=metadata):
        raise ValueError('Strict resume source/assets/task/dimensions/num_envs mismatch; use a fresh independent actor for changed scale/config')


def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--resume');p.add_argument('--num_envs',type=int,default=1);p.add_argument('--iterations',type=int,default=3);p.add_argument('--warmup_steps',type=int,default=3200);p.add_argument('--gpu_readback',action='store_true');p.add_argument('--collision_room',action='store_true');p.add_argument('--trace',action='store_true');p.add_argument('--difficulty',type=float,default=1.);p.add_argument('--save_interval',type=int,default=10)
    AppLauncher.add_app_launcher_args(p);args=p.parse_args();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='initializing',requested_num_envs=args.num_envs,actor_updates=0,critic_only_updates=0,valid_safety_policy=False,protocol='original native ManagerBased prefix -> measured live handoff; no cold state restore',started_utc=time.time())
    app=raw=None
    def save_report(): (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        app=AppLauncher(args).app
        import torch
        import agile.isaaclab_extras.monkey_patches
        from safety_recovery.native_scene import make_native_cfg
        from single_bottle.loaded_walk_env_cfg import RightBottleLoadedWalkRLEnv
        from safety_recovery.native_runtime import NativeSafetyRuntime
        from safety_recovery.native_control_bridge import NativeControlBridge
        from safety_recovery.natural_prefix import _load_walk_actor
        from safety_recovery.train import runner_config,initialize_actor
        from single_bottle.loaded_walk_ppo import LoadedWalkMaskedPPO
        import rsl_rl.runners.on_policy_runner as rm
        rm.PPO=LoadedWalkMaskedPPO
        torch.set_num_threads(4)
        cfg=make_native_cfg(args.num_envs,args.gpu_readback,args.collision_room,out)
        raw=RightBottleLoadedWalkRLEnv(cfg)
        # Exactly the original natural reset, before any learned action.
        raw.reset(seed=191)
        runtime=NativeSafetyRuntime(raw,out,args.trace,args.difficulty)
        policy,policy_meta=_load_walk_actor(raw.device)
        bridge=NativeControlBridge(raw,policy,runtime)
        report.update(original_policy=policy_meta,actual_device=raw.device,num_envs=raw.num_envs,actions=43,observations=301)
        report['source_sha256']={str(x.relative_to(TRAINING)):hashlib.sha256(x.read_bytes()).hexdigest() for x in (TRAINING/'safety_recovery').glob('*.py')}
        if args.gpu_readback:
            from isaacsim.core.simulation_manager import SimulationManager
            if not SimulationManager.is_gpu_dynamics_enabled():raise RuntimeError('GPU solver disabled')
            report.update(physics_solver='GPU',learner_device=args.device,tensor_readback_device='cpu')
        source_files={}
        for module in tuple(sys.modules.values()):
            filename=getattr(module,'__file__',None)
            if filename and str(filename).endswith('.py'):
                path=Path(filename).resolve()
                if path.is_file() and (TRAINING in path.parents or ORIGINAL in path.parents):
                    source_files[str(path)]=file_sha(path)
        for path in (TRAINING/'safety_recovery').glob('*.py'):
            source_files[str(path.resolve())]=file_sha(path)
        assets={}
        for name,path in dict(room=cfg.scene.office.spawn.usd_path,robot=cfg.scene.robot.spawn.usd_path,
            prefix=policy_meta['checkpoint'],teacher=cfg.actions.lower_body_joint_pos.policy_path,
            upper=cfg.frozen_upper_checkpoint).items():
            assets[name]=dict(path=str(Path(path).resolve()),sha256=file_sha(path))
        metadata=dict(task='native_manager_safety43_v1',actions=43,observations=301,
            num_envs=args.num_envs,difficulty=args.difficulty,gpu_readback=args.gpu_readback,
            learner_device=args.device,collision_room=args.collision_room,
            source=source_files,assets=assets)
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        restored=None
        if args.resume:
            restored=torch.load(args.resume,map_location='cpu',weights_only=False)
            validate_resume(restored,metadata)
            # Persistent state BEFORE warmup; NEVER resume clocks/flags at a new
            # body's initial pose. Handoff must be reached physically again.
            restore_safety_state(runtime,restored['infos']['safety_state'])
            torch.set_rng_state(restored['infos']['torch_rng'].cpu())
            if torch.cuda.is_available() and restored['infos']['cuda_rng'] is not None:
                torch.cuda.set_rng_state_all(restored['infos']['cuda_rng'])
            report.update(actor_updates=restored['infos']['native_report']['actor_updates'],
                critic_only_updates=restored['infos']['native_report']['critic_only_updates'])
        report.update(strict_resume=bool(args.resume),physics_resume='original natural prefix rerun; no physical snapshot restore',
                      fresh_independent_actor=not bool(args.resume))
        trace=open(out/'physical_trace.jsonl','w')
        report['status']='native_approach_validation';save_report()
        for i in range(args.warmup_steps):
            bridge.step(torch.zeros(raw.num_envs,43,device=raw.device))
            if args.trace and (i<5 or i%25==0 or bridge.active.any()):
                for row in runtime.last_physical_trace:trace.write(json.dumps(row)+'\n')
                trace.flush()
            if i%100==0:print('NATIVE_PREFIX',i,raw.scene['robot'].data.root_pos_w.tolist(), 'handoffs',bridge.handoff_count,flush=True)
            if bridge.active.any():break
        report.update(handoffs=bridge.handoff_count,warmup_steps=i+1)
        if not bridge.active.any():raise RuntimeError('No live native handoff; do not allocate PPO or enlarge training')
        report['status']='training';save_report()
        config=runner_config();config['save_interval']=args.save_interval
        current_rng=torch.get_rng_state();current_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        runner=rm.OnPolicyRunner(bridge,config,log_dir=str(out),device=args.device)
        runner.logger_type='tensorboard'
        if restored is not None:
            # Network allocation must not change the resumed RNG after warmup.
            runner.load(args.resume,load_optimizer=True)
            torch.set_rng_state(current_rng)
            if current_cuda is not None:torch.cuda.set_rng_state_all(current_cuda)
            runner.tot_timesteps=restored['infos']['total_timesteps']
            runner.tot_time=restored['infos']['total_time']
        else:initialize_actor(runner.alg.policy)
        actor_samples=int(restored['infos'].get('actor_samples',0)) if restored is not None else 0
        prefix_samples=int(restored['infos'].get('prefix_samples',0)) if restored is not None else 0
        initial_actor={k:v.detach().cpu().clone() for k,v in runner.alg.policy.actor.state_dict().items()}
        optimizer_step=runner.alg.optimizer.step
        def opt_step(*a,**kw):
            grads=[v.grad for v in runner.alg._actor_parameters if v.grad is not None]
            norm=sum(float(g.square().sum()) for g in grads)**.5
            if grads and not all(torch.isfinite(g).all() for g in grads):raise RuntimeError('Nonfinite safety actor gradient')
            result=optimizer_step(*a,**kw)
            report['actor_updates' if grads else 'critic_only_updates']+=1
            report['peak_actor_gradient']=max(report.get('peak_actor_gradient',0),norm)
            if (report['actor_updates']+report['critic_only_updates'])%40==0:save_report()
            return result
        runner.alg.optimizer.step=opt_step
        oldsave=runner.save
        def checkpoint(path,infos=None):
            path=Path(path)
            if path.exists():path=path.with_name(path.stem+'_'+str(time.time_ns())+path.suffix)
            delta=sum(float((v.detach().cpu()-initial_actor[k]).square().sum()) for k,v in runner.alg.policy.actor.state_dict().items())**.5
            report['actor_parameter_delta_l2']=delta
            oldsave(str(path),infos={'metadata':metadata,'native_report':dict(report),'safety_state':safety_state(runtime),
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                'total_timesteps':runner.tot_timesteps,'total_time':runner.tot_time,
                'actor_samples':actor_samples,'prefix_samples':prefix_samples})
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            record=dict(path=str(path),sha256=sha,iteration=runner.current_learning_iteration,actor_updates=report['actor_updates'],critic_only_updates=report['critic_only_updates'],actor_parameter_delta_l2=delta,peak_actor_gradient=report.get('peak_actor_gradient',0),actual_actor_samples=actor_samples,prefix_samples=prefix_samples,episodes=dict(runtime.archive_episode_counts),stage='actor_updated' if delta>0 else 'no_actor_update_this_invocation',metadata=metadata)
            with open(out/'checkpoint_index.jsonl','a') as f:f.write(json.dumps(record)+'\n')
            report['latest_checkpoint']=record;save_report()
        runner.save=checkpoint;runner.save(out/('model_resume_initial.pt' if restored is not None else 'model_initial.pt'))
        step=bridge.step
        def traced_step(actions):
            nonlocal actor_samples,prefix_samples
            result=step(actions.to(raw.device));mask=result[-1]['loaded_walk_actor_mask'];count=int(mask.sum());actor_samples+=count;prefix_samples+=raw.num_envs-count
            report.update(actual_actor_samples=actor_samples,prefix_samples=prefix_samples)
            report['handoffs']=bridge.handoff_count;report['episodes']=dict(runtime.archive_episode_counts)
            if args.trace:
                for row in runtime.last_physical_trace:trace.write(json.dumps(row)+'\n')
                trace.flush()
            return result
        bridge.step=traced_step
        runner.learn(num_learning_iterations=args.iterations,init_at_random_ep_len=False)
        runner.save(out/'model_final.pt')
        report['actor_parameter_delta_l2']=sum(float((v.detach().cpu()-initial_actor[k]).square().sum()) for k,v in runner.alg.policy.actor.state_dict().items())**.5
        if report['actor_updates']==0 or report['actor_parameter_delta_l2']==0:raise RuntimeError('No actual learned safety actor updates')
        report.update(status='bounded_training_completed',episodes=runtime.archive_episode_counts,handoffs=bridge.handoff_count)
        trace.close()
    except BaseException as e:
        report.update(status='failed',error=repr(e),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        report['ended_utc']=time.time();save_report()
        def shutdown():os._exit(1 if report['status']=='failed' else 0)
        t=threading.Timer(5,shutdown);t.daemon=True;t.start()
        if raw:raw.close()
        if app:app.close(wait_for_replicator=False)
if __name__=='__main__':main()
