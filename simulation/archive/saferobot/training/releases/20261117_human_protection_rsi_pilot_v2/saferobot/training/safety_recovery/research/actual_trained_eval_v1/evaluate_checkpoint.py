#!/usr/bin/env python3
"""Independent deterministic43/301 checkpoint evaluation; no optimizer is built."""
from __future__ import annotations
import argparse,hashlib,json,os,sys,threading,traceback
from pathlib import Path

# Load the entry-side pure schema helper before selecting an immutable env bundle.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from controller_configuration import restore_controller_configuration


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_bundle(checkpoint,root,expected_hash=None):
    """Runs before AppLauncher; extra evaluator files never enter source matching."""
    import torch
    checkpoint=Path(checkpoint).resolve();root=Path(root).resolve()
    actual=digest(checkpoint)
    if expected_hash is None:
        index=checkpoint.parent/'checkpoint_index.jsonl'
        entries=[json.loads(x) for x in index.read_text().splitlines()] if index.exists() else []
        matches=[x for x in entries if Path(x['path']).name==checkpoint.name]
        if len(matches)!=1:raise ValueError('Unique archive hash or --checkpoint_sha256 required')
        expected_hash=matches[0]['sha256']
    if actual!=expected_hash:raise ValueError('Checkpoint SHA mismatch')
    c=torch.load(checkpoint,map_location='cpu',weights_only=False)
    m=(c.get('infos') or {}).get('metadata')
    if not m or m.get('actions')!=43 or m.get('observations')!=301 or m.get('task')!='saferobot_safety_recovery_43_v1':
        raise ValueError('Missing43/301 task provenance')
    if 'controller_configuration' in m:
        expected=m['source'].get('safety_recovery/controller_configuration.py')
        if not expected or digest(Path(__file__).with_name('controller_configuration.py'))!=expected:
            raise ValueError('Entry-side controller configuration helper differs from checkpoint source')
    for relative,expected in m['source'].items():
        path=(root/relative).resolve()
        if root not in path.parents or digest(path)!=expected:raise ValueError('Training source mismatch: '+relative)
    fixed={
        'runner_source':root/'vendor/WBC-AGILE/agile/algorithms/rsl_rl/rsl_rl/runners/on_policy_runner.py',
        'wrapper_source':root/'vendor/WBC-AGILE/agile/rl_env/rsl_rl/vecenv_wrapper.py',
        'masked_ppo_source':root/'single_bottle/loaded_walk_ppo.py'}
    for key,path in fixed.items():
        if digest(path)!=m[key]:raise ValueError('Training dependency mismatch: '+key)
    inputs={}
    candidates=list((root/'safety_recovery/research').glob('*'))+list((root/'safety_recovery/assets').glob('*'))
    for key,expected in m['inputs'].items():
        found=[p for p in candidates if p.is_file() and digest(p)==expected]
        if not found:raise ValueError('Cannot locate verified bundle input '+key)
        inputs[key]=str(found[0].resolve())
    state=c['model_state_dict']
    weights=[v for k,v in state.items() if k.startswith('actor.') and k.endswith('weight')]
    if not weights or weights[0].shape[1]!=301 or weights[-1].shape[0]!=43:
        raise ValueError('Actual actor dimensions mismatch')
    for key in ('obs_norm_state_dict','privileged_obs_norm_state_dict'):
        norm=c.get(key)
        if not norm or not any(v.numel()==301 for v in norm.values() if isinstance(v,torch.Tensor)):
            raise ValueError('Missing301normalizer '+key)
    snapshot=json.loads(Path(inputs['snapshot']).read_text())
    # Verify real robot/teacher assets the frozen environment will load too.
    for entry in snapshot.get('provenance',{}).get('assets',{}).values():
        if isinstance(entry,dict) and 'path' in entry and 'sha256' in entry:
            if digest(entry['path'])!=entry['sha256']:raise ValueError('Snapshot asset mismatch '+entry['path'])
    return c,m,inputs,actual


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--training_code_root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--checkpoint_sha256')
    p.add_argument('--num_envs',type=int,default=4);p.add_argument('--steps',type=int,default=600)
    p.add_argument('--fixed_difficulty',type=float,default=1.)
    args=p.parse_args()
    if args.num_envs<1 or args.steps<1 or not 0<=args.fixed_difficulty<=1:p.error('Invalid evaluation bounds')
    root=Path(args.training_code_root).resolve()
    checkpoint,metadata,inputs,modelhash=verify_bundle(args.checkpoint,root,args.checkpoint_sha256)
    # Never import workspace env or train. Only verified immutable bundle sources.
    for path in (root,root/'vendor/WBC-AGILE',root/'vendor/WBC-AGILE/agile/algorithms/rsl_rl',root/'vendor/IsaacLab/source/isaaclab'):
        sys.path.insert(0,str(path))
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='initializing',checkpoint_sha256=modelhash,training_metadata=metadata,
        deterministic=True,optimizer_created=False,normalizer_updates=False,success=0,failure=0,timeout=0,censored=0,
        initialization=metadata['initialization'],initialization_scope='Observable cold reset is not a solver snapshot; natural prefix is rerun when configured.',
        training_num_envs=metadata['num_envs'],evaluation_num_envs=args.num_envs,fixed_difficulty=args.fixed_difficulty)
    app=env=None
    try:
        from isaaclab.app import AppLauncher
        app=AppLauncher(dict(headless=True,enable_cameras=True,device='cpu')).app
        import torch
        from safety_recovery.env import SafetyRecoveryEnv,SafetyRecoveryEnvCfg
        from safety_recovery.train import runner_config
        from rsl_rl.modules import ActorCritic,EmpiricalNormalization
        if Path(sys.modules[SafetyRecoveryEnv.__module__].__file__).resolve()!=(root/'safety_recovery/env.py').resolve():
            raise RuntimeError('Wrong environment source imported')
        cfg=SafetyRecoveryEnvCfg();cfg.scene.num_envs=args.num_envs;cfg.sim.device='cpu'
        restore_controller_configuration(cfg,metadata)
        cfg.gpu_solver_with_cpu_tensors=True;cfg.seed=metadata['seed']
        cfg.initialization=metadata['initialization'];cfg.continuous_handoff=metadata['continuous_handoff']
        cfg.control_mode=metadata.get('control_mode','train');cfg.fixed_difficulty=args.fixed_difficulty
        cfg.evaluation_mode=False;cfg.rsi_enabled=False;cfg.trace_enabled=True;cfg.output_dir=str(out)
        cfg.snapshot_path=inputs['snapshot'];cfg.scene_path=inputs['scene'];cfg.schedule_path=inputs['schedule']
        env=SafetyRecoveryEnv(cfg)
        from isaacsim.core.simulation_manager import SimulationManager
        if not SimulationManager.is_gpu_dynamics_enabled() or str(env.device)!='cpu':
            raise RuntimeError('Expected GPU solver with CPU tensor readback')
        config=runner_config()['policy'];config.pop('class_name')
        policy=ActorCritic(301,301,43,**config);policy.load_state_dict(checkpoint['model_state_dict'],strict=True)
        norm=EmpiricalNormalization(shape=[301],until=1.e8);norm.load_state_dict(checkpoint['obs_norm_state_dict'],strict=True)
        policy.eval().requires_grad_(False);norm.eval().requires_grad_(False)
        episodes=[0]*args.num_envs;elapsed=[0]*args.num_envs
        with (out/'physical_trace.jsonl').open('w') as stream:
            original_reset=env._reset_idx
            def reset(ids):
                chosen=env.robot._ALL_INDICES if ids is None else ids
                for i in chosen.cpu().tolist():
                    if int(env.episode_length_buf[i])>0:
                        failure=bool(env.failure[i]);success=bool(env.success[i]) and not failure
                        timed=not success and not failure
                        report['success' if success else 'failure' if failure else 'timeout']+=1
                        stream.write(json.dumps(dict(event='before_reset',env=i,episode=episodes[i],success=success,failure=failure,timeout=timed,
                            unsafe=bool(env.unsafe_seen[i]),fall=bool(env.fall_seen[i]),elapsed_s=float(env.clock[i])))+'\n')
                        episodes[i]+=1;elapsed[i]=0
                return original_reset(ids)
            env._reset_idx=reset
            obs,_=env.reset(seed=metadata['seed']);obs=obs['policy']
            with torch.inference_mode():
                for step in range(args.steps):
                    previous=list(episodes)
                    action=policy.act_inference(norm(obs)).clamp(-1,1)
                    obs,_,terminated,truncated,_=env.step(action.to(env.device));obs=obs['policy']
                    for row in env.last_physical_trace:
                        i=row['env'];stream.write(json.dumps(dict(evaluation_step=step+1,episode=previous[i],**row))+'\n')
                    for i in range(args.num_envs):
                        if not bool(terminated[i] or truncated[i]):elapsed[i]+=1
                    stream.flush()
            report['censored']=sum(n>0 for n in elapsed)
            verify_bundle(args.checkpoint,root,modelhash)
            report.update(status='completed',steps=args.steps,episode_counts=episodes,initial_restore_audit=env.initial_restore_audit,post_run_source_hashes_unchanged=True)
    except BaseException as exc:
        report.update(status='failed',error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        (out/'evaluation_report.json').write_text(json.dumps(report,indent=2)+'\n')
        timer=threading.Timer(5,lambda:os._exit(1 if report['status']=='failed' else 0));timer.daemon=True;timer.start()
        try:
            if env is not None:env.close()
        finally:
            if app is not None:app.close(wait_for_replicator=False)

if __name__=='__main__':main()
