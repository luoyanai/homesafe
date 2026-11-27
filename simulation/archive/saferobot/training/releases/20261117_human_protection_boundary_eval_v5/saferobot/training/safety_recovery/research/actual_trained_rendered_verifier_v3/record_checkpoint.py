"""Continuous native video of one actual frozen safety policy; no replay/reset."""
from pathlib import Path
import sys

# Load the entry-side pure schema helper before selecting an immutable env bundle.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from controller_configuration import restore_controller_configuration
import argparse, hashlib, importlib.util, json, os, sys, threading, traceback

def load_file(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    p=argparse.ArgumentParser()
    for key in ('checkpoint','training_code_root','output','visual_scene','visual_audit'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--steps',type=int,default=599)
    args=p.parse_args()
    if not 1<=args.steps<600:raise ValueError('One continuous trial must stop before automatic12s timeout')
    here=Path(__file__).resolve().parent
    verifier=load_file('safety_checkpoint_verifier',here/'evaluate_checkpoint.py')
    root=Path(args.training_code_root).resolve()
    checkpoint,metadata,inputs,sha=verifier.verify_bundle(args.checkpoint,root)
    audit=json.loads(Path(args.visual_audit).read_text())
    if audit['status']!='PASS_EXACT_PHYSICS' or verifier.digest(args.visual_scene)!=audit['output_sha256']:
        raise ValueError('Verified visual scene required')
    if verifier.digest(inputs['scene']) not in audit['input_sha256'].values():raise ValueError('Wrong physical scene')
    for path in (root,root/'vendor/WBC-AGILE',root/'vendor/WBC-AGILE/agile/algorithms/rsl_rl',root/'vendor/IsaacLab/source/isaaclab'):
        sys.path.insert(0,str(path))
    original=Path('/home/ly/saferobot/scene_variants/seated_delivery_v4_continuous')
    sys.path.insert(0,str(original))
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='initializing',checkpoint=str(Path(args.checkpoint).resolve()),checkpoint_sha256=sha,
        training_bundle=str(root),training_metadata=metadata,full_disturbance=1.,frames=0,
        source49_exact_restore=False,continuous_no_reset=True,deterministic_actual_actor=True,
        automatic_physical_termination_suppressed_for_postfailure_visual_observation=True,
        first_failure_s=None,success_seen=False,bimanual_support_seen=False,
        human_contact_seen=False,max_human_contact_N=0.,max_bottle_human_contact_N=0.,
        maximum_standing_s=0.,physical_assets_equal_to_training=True)
    app=env=writer=None
    try:
        from isaaclab.app import AppLauncher
        app=AppLauncher(dict(headless=True,enable_cameras=True,device='cpu')).app
        import torch
        import imageio.v2 as imageio
        from PIL import Image
        from safety_recovery.env import SafetyRecoveryEnv,SafetyRecoveryEnvCfg
        from safety_recovery.train import runner_config
        from rsl_rl.modules import ActorCritic,EmpiricalNormalization
        from visual_lighting_v3 import configure_render
        from tracking_visualization.video import native_rgb,physics_snapshot,assert_physics_unchanged
        cfg=SafetyRecoveryEnvCfg();cfg.scene.num_envs=1;cfg.sim.device='cpu';cfg.gpu_solver_with_cpu_tensors=True
        restore_controller_configuration(cfg,metadata)
        cfg.initialization=metadata['initialization'];cfg.continuous_handoff=metadata['continuous_handoff']
        cfg.control_mode='train';cfg.fixed_difficulty=1.;cfg.evaluation_mode=True;cfg.rsi_enabled=False
        cfg.trace_enabled=True;cfg.output_dir=str(out);cfg.seed=metadata['seed']
        cfg.snapshot_path=inputs['snapshot'];cfg.schedule_path=inputs['schedule'];cfg.scene_path=str(Path(args.visual_scene).resolve())
        cfg.viewer.eye=(3.65,2.5,2.55);cfg.viewer.lookat=(1.55,-.12,.72);cfg.viewer.resolution=(1280,720)
        configure_render(cfg)
        env=SafetyRecoveryEnv(cfg,render_mode='rgb_array')
        config=runner_config()['policy'];config.pop('class_name')
        policy=ActorCritic(301,301,43,**config);policy.load_state_dict(checkpoint['model_state_dict'],strict=True)
        norm=EmpiricalNormalization(shape=[301],until=1.e8);norm.load_state_dict(checkpoint['obs_norm_state_dict'],strict=True)
        policy.eval().requires_grad_(False);norm.eval().requires_grad_(False)
        obs,_=env.reset(seed=metadata['seed']);obs=obs['policy']
        report['initial_root13']=env.robot.data.root_state_w.cpu().tolist()
        report['initial_q']=env.robot.data.joint_pos.cpu().tolist()
        report['initial_bottle13']=env.bottles['right'].data.root_state_w.cpu().tolist()
        reset=env._reset_idx
        def no_reset(ids):
            if len(ids):raise RuntimeError('Continuous video forbids any episode reset')
            return reset(ids)
        env._reset_idx=no_reset
        visuals_module=load_file('safety_evaluation_visuals',here/'evaluation_visuals.py')
        visuals=visuals_module.EvaluationVisuals(env)
        from tracking_visualization.video import RenderCutaway
        cutaway=RenderCutaway(env,enabled=True)
        visuals.audit['ceiling_cutaway']=cutaway.metadata
        env.cfg.viewer.cam_prim_path=visuals_module.CAMERA_PATH
        report['visual_audit']=visuals.audit
        before=physics_snapshot(env);visuals.update()
        for _ in range(48):env.sim.render()
        native_rgb(env,settle_renders=4);assert_physics_unchanged(env,before)
        writer=imageio.get_writer(str(out/'actual_safety_policy.mp4'),fps=25,codec='libx264',quality=8,macro_block_size=1)
        with (out/'physical_trace.jsonl').open('w') as trace,(out/'video_timeline.jsonl').open('w') as timeline:
            def frame(t):
                before=physics_snapshot(env);visuals.update();rgb=native_rgb(env,settle_renders=2);assert_physics_unchanged(env,before)
                writer.append_data(rgb)
                if report['frames']==0:Image.fromarray(rgb).save(out/'first_frame.png')
                if report['frames']%25==0:Image.fromarray(rgb).save(out/'latest_frame.png')
                timeline.write(json.dumps(dict(frame=report['frames'],video_s=report['frames']/25,simulation_elapsed_s=t,physics_step=int(env.common_step_counter)))+'\n')
                report['frames']+=1
            frame(0.)
            with torch.inference_mode():
                for step in range(args.steps):
                    action=policy.act_inference(norm(obs)).clamp(-1,1)
                    obs,_,_,_,_=env.step(action);obs=obs['policy']
                    row=env.last_physical_trace[0];trace.write(json.dumps(row)+'\n');trace.flush()
                    if row['failure'] and report['first_failure_s'] is None:report['first_failure_s']=row['elapsed_s']
                    report['success_seen']|=row['success'];report['bimanual_support_seen']|=row['support_seen']
                    report['human_contact_seen']|=row['unsafe_seen']
                    report['max_human_contact_N']=max(report['max_human_contact_N'],row['person_contact_N'])
                    report['max_bottle_human_contact_N']=max(report['max_bottle_human_contact_N'],row['bottle_person_contact_N'])
                    report['maximum_standing_s']=max(report['maximum_standing_s'],row['standing_s'])
                    if (step+1)%2==0:frame(row['elapsed_s'])
                    if (step+1)%50==0:print(json.dumps(dict(step=step+1,frames=report['frames'],first_failure_s=report['first_failure_s'],human_contact=report['human_contact_seen'])),flush=True)
            report['final_root13']=env.robot.data.root_state_w.cpu().tolist()
        writer.close();writer=None
        verifier.verify_bundle(args.checkpoint,root,sha)
        report.update(status='completed',duration_s=report['frames']/25,
            video_sha256=verifier.digest(out/'actual_safety_policy.mp4'),source_hashes_unchanged=True,
            clean_recovery=report['success_seen'] and not report['human_contact_seen'] and report['first_failure_s'] is None)
    except BaseException as e:
        report.update(status='failed',error=repr(e),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        if writer is not None:writer.close()
        (out/'recording_report.json').write_text(json.dumps(report,indent=2)+'\n')
        timer=threading.Timer(5,lambda:os._exit(0 if report['status']=='completed' else 1));timer.daemon=True;timer.start()
        if env is not None:env.close()
        if app is not None:app.close(wait_for_replicator=False)

if __name__=='__main__':main()
