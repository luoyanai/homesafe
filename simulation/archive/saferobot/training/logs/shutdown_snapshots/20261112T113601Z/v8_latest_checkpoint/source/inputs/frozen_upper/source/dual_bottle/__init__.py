"""Project-owned dual-bottle task specification and Isaac Lab adapters."""
from .task_spec import Phase, TaskSpec, load_task_spec, make_task_spec

__all__ = ['Phase', 'TaskSpec', 'load_task_spec', 'make_task_spec']


def register_envs():
    """Register the configurable physical curriculum without importing Kit."""
    import gymnasium as gym
    for skill in ('Pick', 'Carry', 'Place'):
        name = f'SafeRobot-DualBottle-Fast{skill}-G1-v1'
        if name not in gym.registry:
            gym.register(id=name, entry_point='dual_bottle.fast_env_cfg:FastSkillRLEnv', disable_env_checker=True,
                kwargs={'env_cfg_entry_point': f'dual_bottle.fast_env_cfg:Fast{skill}SkillEnvCfg',
                        'play_env_cfg_entry_point': f'dual_bottle.fast_env_cfg:Fast{skill}SkillEnvCfg',
                        'rsl_rl_cfg_entry_point': f'dual_bottle.fast_env_cfg:Fast{skill}SkillPPORunnerCfg'})
    for skill in ('Pick', 'Carry', 'Place'):
        name = f'SafeRobot-DualBottle-{skill}-G1-v0'
        if name not in gym.registry:
            gym.register(id=name, entry_point='dual_bottle.skills_env_cfg:IndependentSkillRLEnv', disable_env_checker=True,
                kwargs={'env_cfg_entry_point': f'dual_bottle.skills_env_cfg:{skill}SkillEnvCfg',
                        'play_env_cfg_entry_point': f'dual_bottle.skills_env_cfg:{skill}SkillEnvCfg',
                        'rsl_rl_cfg_entry_point': f'dual_bottle.skills_env_cfg:{skill}SkillPPORunnerCfg'})
    for name in ['SafeRobot-DualBottleLift-G1-v0','DualBottleDelivery-G1-v0']:
        if name not in gym.registry:
            gym.register(id=name,entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
                kwargs={'env_cfg_entry_point':'dual_bottle.env_cfg:DualBottleLiftEnvCfg',
                        'play_env_cfg_entry_point':'dual_bottle.env_cfg:DualBottleLiftEnvCfgPlay',
                        'rsl_rl_cfg_entry_point':'dual_bottle.agents:DualBottlePPORunnerCfg'})
    name='SafeRobot-DualBottleLift-RSI-G1-v0'
    if name not in gym.registry:
        gym.register(id=name,entry_point='dual_bottle.rsi_env_cfg:ReferenceStateRLEnv',disable_env_checker=True,
            kwargs={'env_cfg_entry_point':'dual_bottle.rsi_env_cfg:ReferenceStateLiftEnvCfg',
                    'play_env_cfg_entry_point':'dual_bottle.rsi_env_cfg:ReferenceStateLiftEnvCfgPlay',
                    'rsl_rl_cfg_entry_point':'dual_bottle.rsi_env_cfg:ReferenceStatePPORunnerCfg'})
    name='SafeRobot-DualBottle-MotionTracking-G1-v0'
    if name not in gym.registry:
        gym.register(id=name,entry_point='dual_bottle.tracking_env_cfg:MotionTrackingRLEnv',disable_env_checker=True,
            kwargs={'env_cfg_entry_point':'dual_bottle.tracking_env_cfg:MotionTrackingEnvCfg',
                    'play_env_cfg_entry_point':'dual_bottle.tracking_env_cfg:MotionTrackingEnvCfgPlay',
                    'rsl_rl_cfg_entry_point':'dual_bottle.tracking_env_cfg:MotionTrackingPPORunnerCfg'})
