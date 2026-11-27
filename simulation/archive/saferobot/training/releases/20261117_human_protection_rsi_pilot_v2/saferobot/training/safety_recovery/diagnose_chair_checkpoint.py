"""Bounded stochastic rollout of a pinned policy; no optimizer or repair writes.

Uses the checkpoint's immutable environment and a separately pinned read-only
substep recorder. This is a numerical diagnostic, not a training continuation.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, threading, time, traceback
from pathlib import Path

# Load the entry-side pure schema helper before selecting an immutable env bundle.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from controller_configuration import restore_controller_configuration


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module_at(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    p=argparse.ArgumentParser()
    for name in ('checkpoint','checkpoint_sha256','training_code_root','verifier','verifier_sha256','diagnostics','diagnostics_sha256','output'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--num_envs',type=int,default=2048)
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--physics_substeps',type=int,choices=(4,8),default=None)
    p.add_argument('--fixed_difficulty_override',type=float)
    p.add_argument('--chair_max_joint_velocity',type=float)
    args=p.parse_args()
    for name in ('checkpoint','verifier','diagnostics'):
        if sha(getattr(args,name))!=getattr(args,name+'_sha256'):raise RuntimeError(name+' hash mismatch')
    verify=module_at('pinned_checkpoint_verifier',args.verifier).verify_bundle
    checkpoint,metadata,inputs,model_sha=verify(args.checkpoint,args.training_code_root,args.checkpoint_sha256)
    if args.num_envs!=metadata['num_envs']:raise RuntimeError('Diagnosis must preserve checkpoint environment count')
    root=Path(args.training_code_root).resolve()
    for path in (root,root/'vendor/WBC-AGILE',root/'vendor/WBC-AGILE/agile/algorithms/rsl_rl',root/'vendor/IsaacLab/source/isaaclab'):
        sys.path.insert(0,str(path))
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='initializing',checkpoint_sha256=model_sha,source=metadata['source'],inputs=inputs,
        num_envs=args.num_envs,max_control_steps=args.steps,optimizer_created=False,policy_frozen=True,
        stochastic_actions=True,normalizer_updates=False,physical_control_changed=False,
        diagnostic_helper_sha256=args.diagnostics_sha256,entry_sha256=sha(__file__),
        numerical_timestep_override=args.physics_substeps is not None,
        fixed_difficulty_override=args.fixed_difficulty_override,
        chair_max_joint_velocity_rad_s=args.chair_max_joint_velocity)
    app=env=None;started=time.monotonic()
    def save():
        report['wall_seconds']=time.monotonic()-started
        (out/'diagnostic_report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        from isaaclab.app import AppLauncher
        app=AppLauncher(dict(headless=True,enable_cameras=True,device='cuda:0')).app
        import torch
        torch.set_num_threads(4)
        from safety_recovery.env import SafetyRecoveryEnv,SafetyRecoveryEnvCfg
        from safety_recovery.train import runner_config,restore_before_first_reset
        from safety_recovery.finite_guard import FiniteGuard
        from rsl_rl.modules import ActorCritic,EmpiricalNormalization
        diagnostics=module_at('pinned_chair_diagnostics',args.diagnostics)
        cfg=SafetyRecoveryEnvCfg();cfg.scene.num_envs=args.num_envs;cfg.sim.device='cpu'
        restore_controller_configuration(cfg,metadata)
        cfg.gpu_solver_with_cpu_tensors=True;cfg.seed=metadata['seed']
        for name in ('initialization','continuous_handoff','control_mode','fixed_difficulty','evaluation_mode'):
            setattr(cfg,name,metadata[name])
        if args.physics_substeps is not None:
            cfg.decimation=args.physics_substeps;cfg.sim.dt=.02/args.physics_substeps;cfg.sim.render_interval=args.physics_substeps
        if args.fixed_difficulty_override is not None:
            if not 0<=args.fixed_difficulty_override<=1:raise ValueError('Invalid fixed difficulty')
            cfg.fixed_difficulty=args.fixed_difficulty_override
        cfg.rsi_enabled=not metadata['disable_rsi'];cfg.trace_enabled=False;cfg.output_dir=str(out)
        cfg.snapshot_path=inputs['snapshot'];cfg.scene_path=inputs['scene'];cfg.schedule_path=inputs['schedule']
        if args.chair_max_joint_velocity is not None:
            if not 0<args.chair_max_joint_velocity<=1000:raise ValueError('Invalid chair numerical velocity bound')
            from pxr import Usd,UsdPhysics,PhysxSchema,Sdf
            import math
            original_setup=SafetyRecoveryEnv._setup_scene
            def setup_with_explicit_chair_bound(self):
                original_setup(self)
                prefix='/World/envs/env_0'
                joints=[str(prim.GetPath())[len(prefix):] for prim in Usd.PrimRange(self.scene.stage.GetPrimAtPath(prefix+'/Office')) if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in {f'{kind}{i}' for kind in ('Swivel','Axle') for i in range(5)}]
                if len(joints)!=10:raise RuntimeError('Expected exactly original10chair joints')
                # Author a typed attribute outside ChangeBlock. USD cannot
                # resolve a just-applied schema's attribute type inside that
                # block in this pinned Kit version.
                for i in range(self.num_envs):
                    for relative in joints:
                        prim=self.scene.stage.GetPrimAtPath(f'/World/envs/env_{i}'+relative)
                        prim.AddAppliedSchema('PhysxJointAPI')
                        prim.CreateAttribute('physxJoint:maxJointVelocity',Sdf.ValueTypeNames.Float).Set(math.degrees(args.chair_max_joint_velocity))
                report['chair_bound_joint_paths_env0']=joints
            SafetyRecoveryEnv._setup_scene=setup_with_explicit_chair_bound
        env=SafetyRecoveryEnv(cfg)
        from isaacsim.core.simulation_manager import SimulationManager
        if not SimulationManager.is_gpu_dynamics_enabled() or str(env.device)!='cpu':raise RuntimeError('GPU solver/CPU readback mismatch')
        diagnostic=diagnostics.ChairDiagnostics(env,out/'substeps',enabled=True).install()
        FiniteGuard(env,out).install_physics()
        config=runner_config()['policy'];config.pop('class_name')
        policy=ActorCritic(301,301,43,**config).to('cuda:0');policy.load_state_dict(checkpoint['model_state_dict'],strict=True)
        norm=EmpiricalNormalization(shape=[301],until=1.e8).to('cuda:0');norm.load_state_dict(checkpoint['obs_norm_state_dict'],strict=True)
        policy.eval().requires_grad_(False);norm.eval().requires_grad_(False)
        restore_before_first_reset(env,checkpoint)
        if args.fixed_difficulty_override is not None:env.difficulty.fill_(args.fixed_difficulty_override)
        obs,_=env.reset(seed=metadata['seed']);obs=obs['policy']
        # Report actual solver parameters, not just USD defaults.
        view=env.chair.root_physx_view
        native={}
        for name in ('get_dof_stiffnesses','get_dof_dampings','get_dof_max_forces','get_dof_max_velocities','get_dof_armatures','get_masses','get_inertias','get_coms'):
            getter=getattr(view,name,None)
            if getter is not None:
                value=getter().detach().cpu()
                native[name]=dict(env0=value[0].tolist(),all_finite=bool(torch.isfinite(value).all()),shape=list(value.shape))
        (out/'native_chair_parameters.json').write_text(json.dumps(native,indent=2)+'\n')
        anchor=diagnostics.chair_fk_anchor_audit(env)
        (out/'initial_native_anchor_audit.json').write_text(json.dumps(anchor)+'\n')
        report.update(status='running',physics_solver='GPU',difficulty_min=float(env.difficulty.min()),difficulty_max=float(env.difficulty.max()),control_dt=env.step_dt,physics_dt=env.physics_dt)
        save();print(json.dumps({k:report[k] for k in ('status','num_envs','physics_solver','difficulty_min','difficulty_max')}),flush=True)
        with torch.inference_mode():
            for step in range(args.steps):
                action=policy.act(norm(obs.to('cuda:0'))).clamp(-1,1)
                obs,_,terminated,truncated,_=env.step(action.cpu());obs=obs['policy']
                report.update(control_steps=step+1,reset_events=int(diagnostic.serial.sum()),recorded_trigger_envs=sorted(diagnostic.dumped),
                    native_chair_joint_speed_peak=diagnostic.max_finite_joint_speed,native_chair_root_speed_peak=diagnostic.max_finite_root_speed)
                if (step+1)%25==0:
                    save();print(json.dumps(dict(control_steps=step+1,reset_events=report['reset_events'],trigger_envs=report['recorded_trigger_envs'],wall_seconds=report['wall_seconds'])),flush=True)
                if getattr(diagnostic,'nonfinite_detected',False):raise RuntimeError('Native chair nonfinite captured')
        report['status']='bounded_rollout_completed'
    except BaseException as exc:
        report.update(status='failed_with_evidence',error=repr(exc),traceback=traceback.format_exc())
        if env is not None:
            report['actual_sim_substeps']=getattr(env,'_sim_step_counter',None)
        print(json.dumps(dict(status=report['status'],error=report['error'])),flush=True)
    finally:
        verify(args.checkpoint,args.training_code_root,model_sha)
        for name in ('verifier','diagnostics'):
            if sha(getattr(args,name))!=getattr(args,name+'_sha256'):report['status']='source_modified_during_run'
        report['checkpoint_unchanged']=sha(args.checkpoint)==model_sha;save()
        timer=threading.Timer(5,lambda:os._exit(0 if report['status']=='bounded_rollout_completed' else 1));timer.daemon=True;timer.start()
        if env is not None:env.close()
        if app is not None:app.close(wait_for_replicator=False)


if __name__=='__main__':main()
