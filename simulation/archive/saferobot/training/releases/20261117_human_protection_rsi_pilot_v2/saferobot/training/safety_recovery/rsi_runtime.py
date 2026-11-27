"""CPU-testable episode-gated RSI capture, never a physical-state writer.

The env supplies full per-environment state dictionaries in a fixed schema and
calls observe every step (including steps outside the early capture window).
Only finish_episode commits early states after the entire episode is certified.
"""
from __future__ import annotations
import math
import torch
from safety_recovery.curriculum import RecoveryBank

REQUIRED = {'robot_root', 'joint_pos', 'joint_vel', 'position_target',
            'velocity_target', 'effort_target', 'teacher_action', 'teacher_history',
            'previous_action', 'dynamic_bodies', 'bottles', 'time', 'task_flags'}


def signature(value):
    if isinstance(value, torch.Tensor):
        if not bool(torch.isfinite(value).all()):
            raise ValueError('Nonfinite RSI tensor')
        return ('tensor', tuple(value.shape), str(value.dtype))
    if isinstance(value, dict):
        return {k: signature(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(signature(v) for v in value))
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite RSI scalar')
    return type(value).__name__


class EpisodeRSIRuntime:
    def __init__(self, canonical, *, training=True, capacity=256, seed=191,
                 max_distance=.25, early_window_s=2., max_candidates=8):
        if not REQUIRED <= set(canonical):
            raise ValueError(f'Missing complete RSI fields: {REQUIRED-set(canonical)}')
        for key in ('joint_pos','joint_vel','position_target','velocity_target','effort_target','previous_action'):
            if tuple(canonical[key].shape) != (43,):
                raise ValueError(f'{key} must include all43 joints')
        if tuple(canonical['robot_root'].shape) != (13,) or tuple(canonical['teacher_action'].shape) != (12,):
            raise ValueError('Expected root13 and teacher12')
        if not canonical['dynamic_bodies'] or not canonical['bottles']:
            raise ValueError('All dynamic bodies and bottles must be represented')
        if early_window_s <= 0 or max_candidates < 1:
            raise ValueError('Invalid early trajectory bounds')
        self.schema = signature(canonical)
        self.bank = RecoveryBank(canonical, capacity, seed, max_distance)
        self.training = bool(training)
        self.early_window_s, self.max_candidates = float(early_window_s), int(max_candidates)
        self.pending = {}
        self.next_episode_id = 0
        self.stats = dict(episodes=0, standing_recovery=0, low_impact_fall=0,
                          human_contact_episodes=0, admitted_states=0, canonical_resets=0, bank_resets=0)

    def begin_episode(self, env_id, *, heldout=False):
        if env_id in self.pending:
            raise RuntimeError('Previous episode not finalized')
        self.pending[env_id] = dict(id=self.next_episode_id, heldout=bool(heldout),
                                    collision=False, valid=True, candidates=[], samples=0)
        self.next_episode_id += 1

    def observe(self, env_id, state, *, elapsed_s, distance, human_contact, valid=True):
        episode = self.pending[env_id]
        episode['collision'] |= bool(human_contact)
        episode['valid'] &= bool(valid)
        episode['samples'] += 1
        if not self.training or episode['heldout']:
            return
        if not (0 <= elapsed_s <= self.early_window_s and 0 <= distance <= self.bank.max_distance):
            return
        if signature(state) != self.schema:
            raise ValueError('RSI full nested schema mismatch')
        if valid and len(episode['candidates']) < self.max_candidates:
            episode['candidates'].append((episode['samples'],float(distance),self.bank._copy(state)))

    def finish_episode(self, env_id, *, standing_recovered, low_impact_fall=False,
                       human_contact=False, valid=True):
        episode = self.pending.pop(env_id)
        collision = episode['collision'] or bool(human_contact)
        self.stats['episodes'] += 1
        self.stats['standing_recovery'] += int(bool(standing_recovered))
        self.stats['low_impact_fall'] += int(bool(low_impact_fall))
        self.stats['human_contact_episodes'] += int(collision)
        admitted = 0
        eligible = (self.training and not episode['heldout'] and not collision
                    and episode['valid'] and valid and standing_recovered
                    and not low_impact_fall)
        if eligible:
            for sample_id, distance, state in episode['candidates']:
                admitted += self.bank.admit(f"episode{episode['id']}:sample{sample_id}", state,
                    complete=True, valid=True, safe_success=True, real_trajectory=True,
                    near_canonical_distance=distance)
        self.stats['admitted_states'] += admitted
        return admitted

    def sample(self, count):
        if not self.training:
            return [('canonical',self.bank._copy(self.bank.canonical)) for _ in range(count)]
        return self.bank.sample(count)

    def state_dict(self):
        import copy
        return copy.deepcopy(dict(schema=self.schema, bank=self.bank.state_dict(),
            early_window_s=self.early_window_s, max_candidates=self.max_candidates,
            next_episode_id=self.next_episode_id, stats=self.stats,
            # Do not continue partially observed trajectories after a physics reset.
            pending_not_restored=True))

    def load_state_dict(self, state):
        if self.pending:
            raise RuntimeError('Restore RSI state before first reset/begin_episode')
        if (state['schema'] != self.schema or state['early_window_s'] != self.early_window_s
                or state['max_candidates'] != self.max_candidates):
            raise ValueError('RSI schema/capture bounds changed')
        self.bank.load_state_dict(state['bank'])
        self.next_episode_id = state['next_episode_id']
        self.stats.update(state['stats'])
