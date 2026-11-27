"""Separate learned action dimensions from the physical motor action manager."""
from collections.abc import Mapping


def _field(cfg, name, default=None):
    return cfg.get(name, default) if isinstance(cfg, Mapping) else getattr(cfg, name, default)


def configured_policy_observation_dim(cfg, actual_dim=None):
    """Read an explicit173/205 schema; never pad an old checkpoint implicitly."""
    layout = _field(cfg, 'skill_observation_layout', {}) or {}
    explicit = _field(cfg, 'fast_policy_observation_dim')
    declared = layout.get('policy_width')
    if explicit is not None and declared is not None and int(explicit) != int(declared):
        raise ValueError('Fast observation dimension and saved layout disagree')
    width = explicit if explicit is not None else declared
    if width is None:
        if actual_dim is None:
            raise ValueError('Missing saved policy observation dimension')
        width = actual_dim
    width = int(width)
    if width not in (173, 205):
        raise ValueError('Independent fast policy observations must be173 or205')
    if actual_dim is not None and int(actual_dim) != width:
        raise ValueError(f'Policy observation manager emits{actual_dim}, saved configuration requires{width}')
    if width == 205 and (int(layout.get('schema_version', 0)) != 4
            or int(layout.get('base_prefix_width', 0)) != 173
            or int(layout.get('payload_feedback_width', 0)) != 32
            or int(layout.get('last_action_width', 0)) != 35):
        raise ValueError('Observation205 requires schema4 with unchanged173 prefix, append32 and motor35 history')
    return width


def validate_fast_observation_contract(raw, actual_dim=None):
    """Check actual manager term order, including an append-only feedback tail."""
    if actual_dim is None:
        actual_dim = raw.observation_manager.group_obs_dim['policy'][0]
    width = configured_policy_observation_dim(raw.cfg, actual_dim)
    names = list(raw.observation_manager.active_terms['policy'])
    dims = [tuple(x) for x in raw.observation_manager.group_obs_term_dim['policy']]
    expected_names = ['base_lin_vel', 'base_ang_vel', 'gravity', 'joint_pos', 'joint_vel', 'task', 'actions']
    expected_dims = [(3,), (3,), (3,), (43,), (43,), (43,), (35,)]
    if width == 205:
        expected_names += ['payload_feedback']
        expected_dims += [(32,)]
    if names != expected_names or dims != expected_dims:
        raise ValueError('Fast observation term order, base173 prefix or actual motor35 history changed')
    return {'policy_width': width, 'base_prefix_width': 173,
        'payload_feedback_width': width-173, 'last_action_width': 35,
        'term_names': names, 'term_dims': dims}


def validate_policy_network_dimensions(model_state, obs_dim, action_dim, normalizer=None):
    """Match saved actor and optional normalizer to its declared sensor width."""
    weights = [value for name, value in model_state.items()
        if name.startswith('actor.') and name.endswith('weight')]
    if not weights or weights[0].shape[1] != obs_dim or weights[-1].shape[0] != action_dim:
        raise ValueError(f'Actual actor weights must consume{obs_dim} observations and emit{action_dim} actions')
    if normalizer is not None and (normalizer['_mean'].shape != (1, obs_dim)
            or normalizer['_std'].shape != (1, obs_dim)):
        raise ValueError(f'Saved observation normalizer must have width{obs_dim}')


def validate_right_observation_contract(raw, actual_dim):
    """A separate task schema prevents silent reuse of dual-bottle weights."""
    layout = raw.cfg.right_observation_layout
    width = int(raw.cfg.right_policy_observation_dim)
    names = list(raw.observation_manager.active_terms['policy'])
    dims = [tuple(x) for x in raw.observation_manager.group_obs_term_dim['policy']]
    if (layout.get('schema_version') != 1 or width != int(actual_dim)
            or width != int(layout.get('policy_width', -1))
            or names != list(layout.get('term_names', []))
            or dims != [tuple(x) for x in layout.get('term_dims', [])]):
        raise ValueError('Right-bottle observation terms do not match their separate saved schema')
    if width != 151 or layout.get('kind') != 'right_bottle_natural_pickcarry':
        raise ValueError('Right-bottle upper residual policy requires its separate151 observation schema')
    if int(raw.cfg.right_policy_action_dim) != 8 or raw.action_manager.total_action_dim != 35:
        raise ValueError('Right-bottle contract requires eight residuals and 35 internal motor commands')
    return {'policy_width': width, 'term_names': names, 'term_dims': dims}


def is_loaded_walk_config(cfg):
    return (_field(cfg, 'right_observation_layout', {}) or {}).get('kind') == 'right_bottle_loaded_walk_v1'


def validate_loaded_walk_observation_contract(raw, actual_dim):
    """Validate the lower residual actor separately from the frozen upper actor."""
    layout = raw.cfg.right_observation_layout
    names = list(raw.observation_manager.active_terms['policy'])
    dims = [tuple(x) for x in raw.observation_manager.group_obs_term_dim['policy']]
    expected_names = ['base_lin_vel', 'base_ang_vel', 'gravity', 'joint_pos', 'joint_vel',
                      'physical_command', 'previous_leg_residual', 'payload']
    expected_dims = [(3,), (3,), (3,), (43,), (43,), (4,), (12,), (32,)]
    if (not is_loaded_walk_config(raw.cfg) or layout.get('schema_version') != 1
            or int(raw.cfg.right_policy_observation_dim) != 143 or int(actual_dim) != 143
            or int(layout.get('policy_width', -1)) != 143
            or names != list(layout.get('term_names', []))
            or dims != [tuple(x) for x in layout.get('term_dims', [])]
            or names != expected_names or dims != expected_dims):
        raise ValueError('Loaded-walk actor requires its explicit schema1 observation143 terms and order')
    if int(raw.cfg.right_policy_action_dim) != 12 or raw.action_manager.total_action_dim != 35:
        raise ValueError('Loaded-walk contract requires12 leg residuals and35 internal motor commands')
    return {'policy_width': 143, 'policy_action_width': 12,
        'kind': layout['kind'], 'term_names': names, 'term_dims': dims}


def make_policy_vec_env(env, clip_actions=None):
    from agile.rl_env.rsl_rl import RslRlVecEnvWrapper
    wrapper = RslRlVecEnvWrapper(env, clip_actions=clip_actions)
    right_width = getattr(env.unwrapped.cfg, 'right_policy_action_dim', None)
    width = right_width if right_width is not None else getattr(env.unwrapped.cfg, 'fast_policy_action_dim', None)
    if width is not None:
        import gymnasium as gym
        import numpy as np
        width = int(width)
        if is_loaded_walk_config(env.unwrapped.cfg):
            validate_loaded_walk_observation_contract(env.unwrapped, wrapper.num_obs)
        elif right_width is not None:
            validate_right_observation_contract(env.unwrapped, wrapper.num_obs)
        else:
            if width != 12 or env.unwrapped.action_manager.total_action_dim != 35:
                raise ValueError('Fast policy contract is 12 commands mapped internally to 35 physical motor actions')
            validate_fast_observation_contract(env.unwrapped, wrapper.num_obs)
        wrapper.num_actions = width
        env.unwrapped.single_action_space = gym.spaces.Box(-1., 1., shape=(width,), dtype=np.float32)
        env.unwrapped.action_space = gym.vector.utils.batch_space(env.unwrapped.single_action_space, wrapper.num_envs)
    return wrapper
