"""Short real-PhysX stage/config/contact smoke test; no policy-success claim."""
import argparse
import json
from pathlib import Path


def main():
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=int,default=0)
    parser.add_argument('--num_envs',type=int,default=2)
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--height-normalized',type=float,default=0.,
                        help='Lower-policy height action [-1,1]; 0=.70m, 1=.72m.')
    parser.add_argument('--diagnostic-only-ignore-forbidden-contact',action='store_true',
                        help='Record every contact frame without forbidden-contact reset; never reports task/validation pass.')
    parser.add_argument('--report',type=Path,default=Path(__file__).with_name('smoke_report.json'))
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args();launcher=AppLauncher(args);app=launcher.app
    env=None
    report={'stage':args.stage,'scope':'Only finite actions/rewards, shapes, contacts and termination attribution; not task success.'}
    try:
        import gymnasium as gym
        import torch
        import dual_bottle
        from dual_bottle.env_cfg import DualBottleLiftEnvCfg
        dual_bottle.register_envs()
        cfg=DualBottleLiftEnvCfg();cfg.set_stage(args.stage);cfg.scene.num_envs=args.num_envs
        cfg.contact_debug=True
        cfg.diagnostic_only_ignore_forbidden_contact=args.diagnostic_only_ignore_forbidden_contact
        cfg.contact_debug_record_history=args.diagnostic_only_ignore_forbidden_contact
        cfg.sim.device=args.device
        env=gym.make('DualBottleDelivery-G1-v0',cfg=cfg).unwrapped
        obs,_=env.reset();action=torch.zeros((env.num_envs,env.action_manager.total_action_dim),device=env.device)
        if not -1.<=args.height_normalized<=1.:raise ValueError('--height-normalized must lie in [-1,1]')
        action[:,-1]=args.height_normalized
        counts={name:0 for name in env.termination_manager.active_terms}
        force_samples=[];finite=True
        for _ in range(args.steps):
            obs,reward,terminated,truncated,_=env.step(action)
            finite=finite and bool(torch.isfinite(reward).all()) and bool(torch.isfinite(obs['policy']).all())
            for name in counts:counts[name]+=int(env.termination_manager.get_term(name).sum())
            force_samples.append(torch.stack([env.scene[f'bottle_{side}_support'].data.force_matrix_w.sum(dim=(1,2))
                                             for side in ('left','right')],1).detach().cpu())
        support=torch.stack(force_samples)
        report.update(passed=finite and not args.diagnostic_only_ignore_forbidden_contact,
            interface_finite=finite,
            diagnostic_only=args.diagnostic_only_ignore_forbidden_contact,
            disabled_terminations=['forbidden_contact'] if args.diagnostic_only_ignore_forbidden_contact else [],
            physical_task_success=False,task_scope=cfg.task_scope,
            office_floor_collision_mode=cfg.office_floor_collision_mode,
            height_command_m=.70+.02*args.height_normalized,
            observation_shape=list(obs['policy'].shape),action_shape=list(action.shape),
            lower_policy_observation_shape=list(obs['agile_policy'].shape),
            termination_counts=counts,
            maximum_table_support_force_n=torch.linalg.vector_norm(support,dim=-1).amax(dim=(0,1)).tolist(),
            final_table_support_force_n=support[-1].tolist(),
            final_base_positions=env.scene['robot'].data.root_pos_w.detach().cpu().tolist(),
            final_bottle_positions={side:env.scene['bottle_'+side].data.root_pos_w.detach().cpu().tolist() for side in ('left','right')})
        debug=getattr(env,'_dual_contact_debug',None)
        if debug is not None:
            maxima=debug['maximum_force_n'].detach().cpu().tolist()
            report['contact_diagnostics']={
                'signal':debug['signal'],'forbidden_threshold_n':debug['threshold_n'],
                'maximum_per_body_force_n':sorted(
                    [{'name':name,'force_n':force,'forbidden':name in debug['forbidden_body_names']}
                     for name,force in zip(debug['body_names'],maxima)],
                    key=lambda item:item['force_n'],reverse=True),
                'forbidden_event_count_before_reset':debug['event_count'],
                'forbidden_event_snapshots_before_reset':debug['events'],
                'force_history_body_names':debug['body_names'],
                'per_frame_force_history':debug['force_history']}
    except Exception as error:
        import traceback
        report.update(passed=False,exception=repr(error),traceback=traceback.format_exc());traceback.print_exc()
    finally:
        if env is not None:env.close()
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2))
        print('DUAL_BOTTLE_SMOKE',json.dumps(report),flush=True)
        app.app.post_quit(0 if report.get('passed') else 1);app.update();app.close()
    return 0 if report.get('passed') else 1


if __name__=='__main__':raise SystemExit(main())
