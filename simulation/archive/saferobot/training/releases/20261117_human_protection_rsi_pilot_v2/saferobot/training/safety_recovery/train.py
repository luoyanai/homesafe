"""Independent full-body recovery PPO entry. Importing this module never starts Kit."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import threading
from pathlib import Path
import sys
import traceback
import time

TASK = 'saferobot_safety_recovery_43_v1'
TRAINING = Path(__file__).resolve().parents[1]


def runner_config(*, learning_rate=3e-4, ppo_schedule='fixed', desired_kl=.01):
    if not math.isfinite(learning_rate) or learning_rate<=0 or ppo_schedule not in ('fixed','adaptive') or not math.isfinite(desired_kl) or desired_kl<=0:
        raise ValueError('Invalid PPO learning rate, schedule or desired KL')
    return dict(num_steps_per_env=64, save_interval=50, empirical_normalization=True,
        logger='tensorboard', experiment_name=TASK,
        policy=dict(class_name='ActorCritic', init_noise_std=.1, noise_std_type='scalar',
                    actor_hidden_dims=[256, 256, 128], critic_hidden_dims=[256, 256, 128], activation='elu'),
        algorithm=dict(class_name='PPO', gamma=.995, lam=.97, num_learning_epochs=5,
            num_mini_batches=8, entropy_coef=.001, learning_rate=learning_rate,
            schedule=ppo_schedule, desired_kl=desired_kl, clip_param=.2, value_loss_coef=1., max_grad_norm=1.,
            use_clipped_value_loss=True))


def initialize_actor(policy):
    import torch
    layers = [x for x in policy.actor.modules() if isinstance(x, torch.nn.Linear)]
    if not layers or layers[-1].out_features != 43 or policy.std.shape != (43,):
        raise ValueError('Expected independent43-action scalar-noise policy')
    with torch.no_grad():
        layers[-1].weight.zero_()
        layers[-1].bias.zero_()
        policy.std.fill_(.1)


def initialize_from_parent(runner, checkpoint, *, noise_std=.03, metadata=None):
    """Copy the common actor and actor normalizer; critic/optimizer stay fresh."""
    import torch
    if not 0 < noise_std <= 1:
        raise ValueError('Initial actor noise must be in (0,1]')
    if metadata is not None:
        parent=checkpoint['infos']['metadata']
        for key in ('task','actions','observations','privileged_observations','initialization','inputs'):
            if parent.get(key)!=metadata.get(key):
                raise ValueError(f'Common parent {key} differs from current original49 contract')
        if parent.get('actions')!=43 or parent.get('observations')!=301:
            raise ValueError('Common parent must be the 301-observation/43-action actor')
    policy=runner.alg.policy
    actor={k.removeprefix('actor.'):v for k,v in checkpoint['model_state_dict'].items()
           if k.startswith('actor.')}
    policy.actor.load_state_dict(actor,strict=True)
    runner.obs_normalizer.load_state_dict(checkpoint['obs_norm_state_dict'],strict=True)
    with torch.no_grad():policy.std.fill_(noise_std)


def warmstart_audit(runner, checkpoint, observations):
    """Compare against independently loaded parent modules without advancing RNG or norms."""
    import copy
    import torch
    actor=runner.alg.policy.actor
    parent_actor=copy.deepcopy(actor).eval()
    parent_actor.load_state_dict({k.removeprefix('actor.'):v for k,v in checkpoint['model_state_dict'].items() if k.startswith('actor.')},strict=True)
    parent_norm=copy.deepcopy(runner.obs_normalizer).eval()
    parent_norm.load_state_dict(checkpoint['obs_norm_state_dict'],strict=True)
    current_actor=copy.deepcopy(actor).eval()
    current_norm=copy.deepcopy(runner.obs_normalizer).eval()
    with torch.inference_mode():
        parent_normalized=parent_norm(observations)
        current_normalized=current_norm(observations)
        parent_output=parent_actor(parent_normalized)
        current_output=current_actor(current_normalized)
    actor_equal=all(torch.equal(v,parent_actor.state_dict()[k]) for k,v in actor.state_dict().items())
    norm_equal=all(torch.equal(v,parent_norm.state_dict()[k]) for k,v in runner.obs_normalizer.state_dict().items())
    exact=bool(actor_equal and norm_equal and torch.equal(parent_normalized,current_normalized) and torch.equal(parent_output,current_output))
    if not exact:raise RuntimeError('Warmstart parent actor/normalizer equivalence audit failed')
    return dict(exact_match=exact,actor_parameters_equal=actor_equal,normalizer_state_equal=norm_equal,
        observation_source='first_reset_before_training',observation_count=len(observations),
        normalization_max_abs_error=float((parent_normalized-current_normalized).abs().max()),
        actor_output_max_abs_error=float((parent_output-current_output).abs().max()),
        parent_actor_output=parent_output.cpu().tolist(),initial_actor_output=current_output.cpu().tolist(),
        noise_std=float(runner.alg.policy.std[0].detach()),critic_and_optimizer_transferred=False)


def experiment_budget(args):
    config=runner_config()
    return dict(iterations=args.iterations,rollout_steps_per_env=config['num_steps_per_env'],
        num_envs=args.num_envs,samples=args.iterations*config['num_steps_per_env']*args.num_envs,
        optimizer_steps=args.iterations*config['algorithm']['num_learning_epochs']*
            config['algorithm']['num_mini_batches'],save_interval=args.save_interval)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_checkpoint(checkpoint, metadata):
    required = {'model_state_dict', 'optimizer_state_dict', 'iter', 'infos',
                'obs_norm_state_dict', 'privileged_obs_norm_state_dict'}
    if not required <= set(checkpoint):
        raise ValueError('Incomplete strict-resume checkpoint/normalizers')
    saved={k:v for k,v in checkpoint['infos']['metadata'].items() if k!='training_budget'}
    current={k:v for k,v in metadata.items() if k!='training_budget'}
    if saved != current:
        raise ValueError('Resume task, source, asset or dimensions changed')



def restore_before_first_reset(env, checkpoint):
    import torch
    infos = checkpoint['infos']
    state = infos['env_training_state']
    if state is not None:
        if not hasattr(env, 'load_training_state'):
            raise RuntimeError('Checkpoint RSI state cannot be restored')
        env.load_training_state(state)
    torch.set_rng_state(infos['torch_rng'].cpu())
    if infos['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all(infos['cuda_rng'])



def jsonable(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
        return value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, dict):
        return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def episode_statistics(env):
    fields = ('total_episodes','total_successes','total_unsafe','total_low_impact_falls',
              'success_ema','support_force_peak','human_force_peak',
              'peak_support_force','peak_human_force','peak_human','peak_bottle_human',
              'peak_support','support_peak','total_falls','archive_episode_counts')
    result = {k:jsonable(getattr(env,k)) for k in fields if hasattr(env,k)}
    runtime = getattr(env,'rsi_runtime',None)
    if runtime is None:runtime=getattr(getattr(env,'rsi_adapter',None),'runtime',None)
    if runtime is not None and hasattr(runtime,'stats'):
        result['rsi'] = jsonable(runtime.stats)
        result['rsi'].update(bank_size=len(runtime.bank.entries),
            effective=bool(runtime.bank.entries and runtime.stats.get('bank_resets',0)>0))
    return result


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--control_mode',choices=['train','baseline_walk'],default='train')
    p.add_argument('--num_envs', type=int, default=4096)
    p.add_argument('--iterations', type=int, default=50)
    p.add_argument('--save_interval', type=int, default=25)
    p.add_argument('--initialization', choices=['natural_prefix','observable49','approx_settled49'], default='natural_prefix')
    p.add_argument('--output', required=True)
    p.add_argument('--snapshot', required=True)
    p.add_argument('--scene', required=True)
    p.add_argument('--schedule', required=True)
    p.add_argument('--resume')
    p.add_argument('--initialize_from')
    p.add_argument('--initial_noise_std',type=float,default=.03)
    p.add_argument('--learning_rate',type=float,default=3e-4)
    p.add_argument('--ppo_schedule',choices=['fixed','adaptive'],default='fixed')
    p.add_argument('--desired_kl',type=float,default=.01)
    p.add_argument('--rsi_mode',choices=['off','iterative'],default=None)
    p.add_argument('--experiment_family')
    p.add_argument('--smoke_steps', type=int, default=0)
    p.add_argument('--seed', type=int, default=191)
    p.add_argument('--fixed_difficulty', type=float, default=-1.)
    p.add_argument('--evaluation_mode', action='store_true')
    p.add_argument('--disable_rsi', action='store_true')
    p.add_argument('--trace', action='store_true')
    p.add_argument('--continuous_handoff', action='store_true')
    p.add_argument('--physics_substeps', type=int, choices=[4,8], default=4)
    p.add_argument('--position_first_support', action='store_true')
    p.add_argument('--support_frame_alignment', action='store_true')
    p.add_argument('--preserve_agile_nominal', action='store_true')
    p.add_argument('--recovery_feedback', action='store_true')
    p.add_argument('--bounded_arm_reference', action='store_true')
    p.add_argument('--humanlike_support_orientation', action='store_true')
    p.add_argument('--smooth_support_release', action='store_true')
    p.add_argument('--adaptive_support_recovery', action='store_true')
    p.add_argument('--support_stand_hold', action='store_true')
    p.add_argument('--support_body_target_x', type=float, default=1.66)
    p.add_argument('--chair_max_joint_velocity', type=float, default=None)
    p.add_argument('--physics_backend', choices=['direct','gpu_readback'], default='direct')
    return p


def main():
    # Pin the same AGILE and runner sources as train_task.py; no installed-new-wrapper fallback.
    for path in (TRAINING, TRAINING/'vendor/WBC-AGILE',
                 TRAINING/'vendor/WBC-AGILE/agile/algorithms/rsl_rl',
                 TRAINING/'vendor/IsaacLab/source/isaaclab'):
        sys.path.insert(0, str(path))
    from isaaclab.app import AppLauncher
    p = parser()
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    runner_config(learning_rate=args.learning_rate,ppo_schedule=args.ppo_schedule,desired_kl=args.desired_kl)
    if args.resume and args.initialize_from:p.error('resume and initialize_from are mutually exclusive')
    if not 0 < args.initial_noise_std <= 1:p.error('initial_noise_std must be in (0,1]')
    if args.rsi_mode is not None:
        if args.disable_rsi and args.rsi_mode!='off':p.error('Conflicting RSI settings')
        args.disable_rsi=args.rsi_mode=='off'
    if args.experiment_family and (args.initialization!='observable49' or args.fixed_difficulty!=1. or args.rsi_mode is None or not (args.initialize_from or args.resume)):
        p.error('A common training family requires observable49, fixed_difficulty=1, explicit rsi_mode and initialize_from/resume')
    if args.device is None:
        args.device = 'cuda:0'
    if args.num_envs < 1 or args.iterations < 1 or args.smoke_steps < 0 or args.save_interval < 1:
        p.error('Positive environment/iteration counts required')
    if args.fixed_difficulty != -1. and not 0. <= args.fixed_difficulty <= 1.:
        p.error('fixed_difficulty must be -1 or in [0,1]')
    if args.control_mode=='baseline_walk' and not (args.evaluation_mode and args.smoke_steps):p.error('Baseline is evaluation only')
    if args.evaluation_mode and not args.smoke_steps:
        p.error('evaluation_mode requires smoke_steps; optimizer must stay disabled')
    if args.trace and args.num_envs > 8:
        p.error('physical trace is restricted to <=8 environments')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    app = env = None
    report = dict(task=TASK, requested_num_envs=args.num_envs, requested_device=args.device,
                  status='initializing', automatic_env_reduction=False,
                  requested_training_budget=experiment_budget(args))
    try:
        app = AppLauncher(args).app
        import torch
        from safety_recovery.env import SafetyRecoveryEnv, SafetyRecoveryEnvCfg
        from agile.rl_env.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        cfg = SafetyRecoveryEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = 'cpu' if args.physics_backend=='gpu_readback' else args.device
        cfg.gpu_solver_with_cpu_tensors = args.physics_backend=='gpu_readback'
        cfg.seed = args.seed
        cfg.initialization = args.initialization
        cfg.control_mode = args.control_mode
        cfg.continuous_handoff = args.continuous_handoff
        if not math.isfinite(args.support_body_target_x) or not -.8<=args.support_body_target_x<=3.8:
            raise ValueError('support_body_target_x must be finite within task domain[-.8,3.8]m')
        if args.chair_max_joint_velocity is not None and (not math.isfinite(args.chair_max_joint_velocity) or not 0.<args.chair_max_joint_velocity<=1000.):
            raise ValueError('chair_max_joint_velocity must be finite in (0,1000]rad/s')
        cfg.decimation = args.physics_substeps
        cfg.sim.dt = .02/args.physics_substeps
        cfg.sim.render_interval = args.physics_substeps
        cfg.position_first_support = args.position_first_support
        cfg.support_frame_alignment = args.support_frame_alignment
        cfg.preserve_agile_nominal = args.preserve_agile_nominal
        cfg.recovery_feedback = args.recovery_feedback
        cfg.bounded_arm_reference = args.bounded_arm_reference
        cfg.humanlike_support_orientation = args.humanlike_support_orientation
        cfg.smooth_support_release = args.smooth_support_release
        cfg.adaptive_support_recovery = args.adaptive_support_recovery
        cfg.support_stand_hold = args.support_stand_hold
        cfg.support_body_target_x = args.support_body_target_x
        cfg.chair_joint_velocity_limit_rad_s = args.chair_max_joint_velocity
        cfg.fixed_difficulty = args.fixed_difficulty
        cfg.evaluation_mode = args.evaluation_mode
        cfg.trace_enabled = args.trace
        cfg.rsi_enabled = not args.disable_rsi and not args.evaluation_mode
        # The environment owns the interpretation and validation of these files.
        cfg.snapshot_path = str(Path(args.snapshot).resolve())
        cfg.scene_path = str(Path(args.scene).resolve())
        cfg.schedule_path = str(Path(args.schedule).resolve())
        cfg.output_dir = str(output)
        from safety_recovery.controller_configuration import serialize_controller_configuration
        metadata = dict(task=TASK, actions=43, observations=int(cfg.observation_space),
            privileged_observations=int(cfg.state_space),
            num_envs=args.num_envs, seed=args.seed,
            fixed_difficulty=args.fixed_difficulty, evaluation_mode=args.evaluation_mode,
            disable_rsi=args.disable_rsi, physics_backend=args.physics_backend,
            experiment_family=args.experiment_family, rsi_mode='off' if args.disable_rsi else 'iterative',
            common_parent_sha256=digest(args.initialize_from) if args.initialize_from else None,
            initialization_transfer='actor_and_actor_normalizer_only_fresh_critic_optimizer',
            initial_noise_std=args.initial_noise_std, training_budget=experiment_budget(args),
            ppo_hyperparameters=runner_config(learning_rate=args.learning_rate,ppo_schedule=args.ppo_schedule,desired_kl=args.desired_kl)['algorithm'],
            initialization=args.initialization,control_mode=args.control_mode,continuous_handoff=args.continuous_handoff, actor_optimizer='LoadedWalkMaskedPPO',
            controller_configuration=serialize_controller_configuration(cfg),
            masked_ppo_source=digest(TRAINING/'single_bottle/loaded_walk_ppo.py'),
            inputs={k: digest(getattr(args, k)) for k in ('snapshot','scene','schedule')},
            source={str(f.relative_to(TRAINING)): digest(f) for f in
                    sorted((TRAINING/'safety_recovery').glob('*.py'))},
            original_run='continuous41_larger_water_contact_fall_hd',
            runner_source=digest(sys.modules[OnPolicyRunner.__module__].__file__),
            wrapper_source=digest(sys.modules[RslRlVecEnvWrapper.__module__].__file__))
        checkpoint = None
        if args.resume:
            checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
            metadata['common_parent_sha256']=checkpoint['infos']['metadata'].get('common_parent_sha256')
            validate_checkpoint(checkpoint, metadata)
            # Preserve archive identity; each continuation budget lives in its report.
            if 'training_budget' in checkpoint['infos']['metadata']:
                metadata['training_budget']=checkpoint['infos']['metadata']['training_budget']
        env = SafetyRecoveryEnv(cfg)
        from safety_recovery.finite_guard import FiniteGuard
        finite_guard=FiniteGuard(env,output)
        finite_guard.install_physics()
        # Wrapper construction performs the FIRST reset. Restore bank/RNG first.
        if checkpoint is not None:
            restore_before_first_reset(env, checkpoint)
        env.archive_episode_counts=dict(completed=0,standing_success=0,human_contact=0,fall=0)
        if checkpoint is not None:
            env.archive_episode_counts.update(checkpoint['infos'].get('archive_episode_counts',{}))
        original_reset=env._reset_idx
        def counted_reset(ids):
            chosen=env.robot._ALL_INDICES if ids is None else ids
            active=env.episode_length_buf[chosen]>0
            counts=env.archive_episode_counts
            counts['completed']+=int(active.sum())
            for label,field in (('standing_success','success'),('human_contact','unsafe_seen'),('fall','fall_seen')):
                counts[label]+=int((getattr(env,field)[chosen]&active).sum())
            return original_reset(ids)
        env._reset_idx=counted_reset
        from safety_recovery.masked_prefix import SafetyActorMaskWrapper
        wrapped = SafetyActorMaskWrapper(RslRlVecEnvWrapper(env, clip_actions=1.))
        if checkpoint is not None:
            activity=checkpoint['infos'].get('actor_activity',{})
            wrapped.executed_actor_samples=int(activity.get('actor_samples',0))
            wrapped.executed_prefix_samples=int(activity.get('prefix_samples',0))
        if (wrapped.num_actions !=43 or wrapped.num_envs !=args.num_envs
                or wrapped.num_obs !=metadata['observations']
                or wrapped.num_privileged_obs !=metadata['privileged_observations']):
            raise RuntimeError('Actual environment dimensions differ from cfg/resume schema')
        finite_guard.install_collection(wrapped)
        (output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
        (output/'initial_restore_audit.json').write_text(json.dumps(
            jsonable(getattr(env,'initial_restore_audit',None)),indent=2)+'\n')
        report.update(actual_device=str(env.device), actual_num_envs=env.num_envs,
                      actions=wrapped.num_actions, observations=wrapped.num_obs,
                      cuda_available=torch.cuda.is_available())
        print(json.dumps(report), flush=True)
        if args.physics_backend=='gpu_readback':
            from isaacsim.core.simulation_manager import SimulationManager
            if not SimulationManager.is_gpu_dynamics_enabled() or env.device!='cpu':raise RuntimeError('GPU solver/CPU readback contract failed')
            report.update(physics_solver='GPU',tensor_readback_device='cpu',learner_device=args.device)
        if args.physics_backend=='direct' and str(args.device).startswith('cuda') and not str(env.device).startswith('cuda'):
            raise RuntimeError('CUDA requested but environment is not on CUDA')
        # Runner network allocation consumes RNG; preserve the restored reset stream.
        reset_rng = torch.get_rng_state()
        reset_cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        from single_bottle.loaded_walk_ppo import LoadedWalkMaskedPPO
        import rsl_rl.runners.on_policy_runner as runner_module
        runner_module.PPO=LoadedWalkMaskedPPO
        config=runner_config(learning_rate=args.learning_rate,ppo_schedule=args.ppo_schedule,desired_kl=args.desired_kl);config['save_interval']=args.save_interval
        runner = OnPolicyRunner(wrapped, config, log_dir=str(output), device=args.device)
        from safety_recovery.checkpoint_archive import CheckpointArchive, bank_size
        archive=CheckpointArchive(output,metadata)
        # save() is also used before learn() initializes its logger.
        runner.logger_type='tensorboard'
        updates = {'count': 0, 'actor_updates': 0, 'critic_only_updates': 0,
                   'last_gradient_norm': None, 'peak_gradient_norm': 0.}
        training_started=time.monotonic()
        starting_samples=runner.tot_timesteps
        finite_guard.install_ppo(runner.alg)
        original_save = runner.save
        def save(path, infos=None):
            state = env.get_training_state() if hasattr(env, 'get_training_state') else None
            unique=archive.reserve(path)
            original_save(str(unique), infos=dict(metadata=metadata, env_training_state=state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                total_timesteps=runner.tot_timesteps, total_time=runner.tot_time,
                cumulative_optimizer_updates=updates['count'],
                archive_episode_counts=dict(env.archive_episode_counts),
                optimizer_health=dict(updates),actor_activity=dict(actor_samples=wrapped.executed_actor_samples,
                    prefix_samples=wrapped.executed_prefix_samples)))
            record=archive.record(unique,iteration=runner.current_learning_iteration,
                samples=runner.tot_timesteps,optimizer_updates=updates['count'],
                episodes=episode_statistics(env),bank_size=bank_size(state),
                stage='initial' if updates['count']==0 else 'training')
            report['last_checkpoint']=record
            print(json.dumps(dict(checkpoint=str(unique), iteration=runner.current_learning_iteration,
                                  steps=runner.tot_timesteps,optimizer_updates=updates['count'])), flush=True)
        runner.save = save
        if args.resume:
            infos = runner.load(args.resume, load_optimizer=True)
            torch.set_rng_state(reset_rng)
            if reset_cuda_rng is not None:
                torch.cuda.set_rng_state_all(reset_cuda_rng)
            runner.tot_timesteps = infos['total_timesteps']
            runner.tot_time = infos['total_time']
            starting_samples=runner.tot_timesteps
            updates.update(infos.get('optimizer_health',{}))
            if 'cumulative_optimizer_updates' in infos:
                updates['count']=int(infos['cumulative_optimizer_updates'])
            else:
                # Adam has one native step count per updated parameter.
                updates['count']=max((int(v.get('step',0)) for v in runner.alg.optimizer.state.values()),default=0)
        elif args.initialize_from:
            parent_checkpoint=torch.load(args.initialize_from,map_location='cpu',weights_only=False)
            initialize_from_parent(runner,parent_checkpoint,noise_std=args.initial_noise_std,metadata=metadata)
            audit=warmstart_audit(runner,parent_checkpoint,wrapped.get_observations()[0][:8].to(args.device))
            audit['parent_sha256']=metadata['common_parent_sha256']
            (output/'warmstart_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
            report['warmstart_audit']=audit
        else:
            initialize_actor(runner.alg.policy)
        # Report actual optimizer activity rather than merely constructing PPO.
        optimizer_step = runner.alg.optimizer.step
        def step(*a, **kw):
            grads = [p.grad for p in runner.alg.policy.parameters() if p.grad is not None]
            norm = sum(float(g.detach().square().sum()) for g in grads)**.5
            if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
                finite_guard.fail('before_optimizer_step',[dict(name=name,shape=list(p.grad.shape),nonfinite_count=int((~torch.isfinite(p.grad)).sum())) for name,p in runner.alg.policy.named_parameters() if p.grad is not None and not bool(torch.isfinite(p.grad).all())] or [dict(error='all gradients missing')])
            actor_has_grad=any(p.grad is not None for p in runner.alg._actor_parameters)
            result = optimizer_step(*a, **kw)
            updates['actor_updates' if actor_has_grad else 'critic_only_updates']+=1
            updates['count'] += 1
            updates['last_gradient_norm'] = norm
            updates['peak_gradient_norm'] = max(updates['peak_gradient_norm'], norm)
            report['optimizer_health'] = dict(updates)
            report['actor_activity']=dict(actor_samples=wrapped.executed_actor_samples,
                prefix_samples=wrapped.executed_prefix_samples)
            report['measured_samples_per_wall_second']=(runner.tot_timesteps-starting_samples)/max(1.e-6,time.monotonic()-training_started)
            if updates['count'] == 1 or updates['count'] % 100 == 0:
                print(json.dumps(dict(optimizer_updates=updates['count'], gradient_norm=norm)), flush=True)
            return result
        runner.alg.optimizer.step = step
        if not args.resume:
            runner.save(str(output/'model_initial.pt'))
        if args.smoke_steps:
            with (output/'physical_trace.jsonl').open('w') as trace_stream:
                for smoke_step in range(args.smoke_steps):
                    wrapped.step(torch.zeros((args.num_envs,43), device=env.device))
                    if args.trace:
                        records = getattr(env, 'last_physical_trace', None)
                        if not isinstance(records,list) or not records:
                            raise RuntimeError('trace requested but env pre-reset physical records unavailable')
                        for record in records:
                            trace_stream.write(json.dumps(dict(smoke_step=smoke_step+1, physical=jsonable(record)))+'\n')
                        trace_stream.flush()
                    if smoke_step==0 or (smoke_step+1)%50==0:
                        print(json.dumps(dict(smoke_step=smoke_step+1, episode_statistics=episode_statistics(env))),flush=True)
            report['status'] = 'smoke_completed_no_optimizer'
        else:
            runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
            runner.save(str(output/'model_final.pt'))
            report.update(status='completed', optimizer_updates=updates['count'], steps=runner.tot_timesteps)
    except BaseException as exc:
        report.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if env is not None:
            report.update(episode_statistics=episode_statistics(env),
                contact_channel_contract=jsonable(getattr(getattr(env,'contact_channels',None),'audit',None)),
                chair_reset_audit=jsonable(getattr(env,'chair_reset_audit',None)),
                initial_restore_audit=jsonable(getattr(env,'initial_restore_audit',None)))
        report['cleanup_watchdog_seconds']=5
        (output/'run_report.json').write_text(json.dumps(jsonable(report), indent=2)+'\n')
        # Armed ONLY after training has ended and its report is durable. Leave
        # the daemon armed through interpreter teardown: Kit may hang there too.
        def cleanup_timeout():
            exit_code=1 if report.get('status')=='failed' else 0
            os.write(2,f'Cleanup watchdog: exiting with status {exit_code} after5s\n'.encode())
            os._exit(exit_code)
        watchdog=threading.Timer(5.,cleanup_timeout)
        watchdog.daemon=True
        watchdog.start()
        try:
            try:
                if env is not None:
                    env.close()
            finally:
                if app is not None:
                    app.close(wait_for_replicator=False)
        except BaseException as cleanup_error:
            report.update(status='failed',cleanup_error=repr(cleanup_error))
            (output/'run_report.json').write_text(json.dumps(jsonable(report), indent=2)+'\n')
            raise


if __name__ == '__main__':
    main()
