"""Evaluation-only single-factor forward-command probe after a measured stall.

The saved actor, upper controller, teacher history and physical limits are left
to the task. Only requested body-forward velocity is changed; the existing
physical acceleration/jerk filter still processes every command.
"""
from __future__ import annotations

import torch
from diagnostic_loaded_walk_stall import CorridorStallResidualFade, StallFadeConfig, measured_snapshot


class ForwardStartProbe:
    def __init__(self, raw, speeds):
        if len(speeds) != raw.num_envs or any(not 0. <= v <= .35 for v in speeds):
            raise ValueError('One physical forward speed in[0,.35] per environment required; zero is control')
        self.raw = raw
        self.speeds = torch.tensor(speeds, device=raw.device)
        selected = (self.speeds > 0).nonzero(as_tuple=False).flatten().tolist()
        if not selected:
            raise ValueError('At least one probe speed must be positive')
        # Reuse the independently tested ten-second measured-stall detector.
        # Its returned faded action is deliberately discarded: actor12 is intact.
        self.detector = CorridorStallResidualFade(raw.num_envs, raw.device, raw.step_dt,
            selected_envs=selected, config=StallFadeConfig(enabled=True))
        self.lower = raw.action_manager.get_term('lower_body_joint_pos')
        self.original = self.lower.process_actions
        self.last = {}
        self.lower.process_actions = self.process_actions

    def before_action(self, actor_action):
        snapshot = measured_snapshot(self.raw)
        # The shared detector also accepts wp5. This probe requires the whole
        # measured window at wp6, so narrow its validity on a new snapshot;
        # never change the task's state or the measured tensors in place.
        snapshot = {**snapshot, 'finite': snapshot['finite'] & (snapshot['waypoint'] == 6)}
        self.detector.apply(actor_action, snapshot)

    def process_actions(self, normalized):
        state = self.raw._right_state
        snapshot = measured_snapshot(self.raw)
        eligible = (self.detector.triggered & (state['phase'] == 4) & (state['waypoint'] == 6)
            & snapshot['grasped'] & snapshot['upright'] & ~snapshot['hard_failure'])
        issued = normalized.clone()
        requested_vx = normalized[:, 0].clamp(-1., 1.) * .35
        # Preserve reversal/braking commands. Only a positive forward request
        # toward the unchanged far corridor target is eligible.
        changed = eligible & (requested_vx > .01) & (requested_vx < self.speeds)
        issued[:, 0] = torch.where(changed, self.speeds / .35,
                                  normalized[:, 0])
        self.last = {'triggered': self.detector.triggered.detach().clone(),
            'command_override_active': changed.detach().clone(),
            'requested_vx_original_m_s': requested_vx.detach().clone(),
            'requested_vx_issued_m_s': (issued[:, 0] * .35).detach().clone(),
            'actor_action_modified': False,
            'other_command_components_exact': bool(torch.equal(issued[:, 1:], normalized[:, 1:]))}
        return self.original(issued)

    def reset(self, done):
        self.detector.reset(done)

    def metadata(self):
        detector = self.detector.metadata()
        return {'kind': 'evaluation_only_measured_stall_forward_command_probe',
            'speeds_m_s_by_env': self.speeds.detach().cpu().tolist(),
            'detector': {'kind': 'measurement_only_wp6_stall_detector',
                'eligible_waypoints': [6],
                **{key: detector[key] for key in ('config', 'selected_envs', 'events')}},
            'intervention': 'Only positive requested body vx after10s measured wp6 stall; existing physical command filter retained',
            'actor_upper_teacher_history_physics_limits_modified': False,
            'success_scope': 'Diagnostic intervention; never an unmodified saved-policy success'}

    def close(self):
        self.lower.process_actions = self.original
