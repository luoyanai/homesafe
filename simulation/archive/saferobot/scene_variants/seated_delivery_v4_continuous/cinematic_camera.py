"""Continuous render-only camera plan. No USD, Kit, body or controller writes.

Create one CinematicCamera per native rollout and call sample(postphysics_record)
once per recorded control step (or video frame). All positions are world metres.
The returned focal length uses the native camera's 36mm horizontal aperture.
"""
import math
import numpy as np

INITIAL_EYE = np.array([2.75, 1.1, 2.5])
INITIAL_LOOK = np.array([.75, -.3, .85])
WALK_EYE = np.array([3., 2., 2.60])
FINAL_EYE = np.array([.15, 1.9, 2.55])
FINAL_LOOK = np.array([1.65, .35, .4])


def smooth(u):
    u = float(np.clip(u, 0., 1.))
    return u*u*u*(10.+u*(-15.+6.*u))


def scalar(value):
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


class CinematicCamera:
    def __init__(self, look_time_constant_s=.30):
        if look_time_constant_s <= 0:
            raise ValueError('Positive camera look smoothing time required')
        self.tau = float(look_time_constant_s)
        self.last_t = None
        self.filtered_root = None
        self.walk_start = self.final_start = None
        self.last_result = None

    def sample(self, record):
        t = float(record['simulated_seconds'])
        if self.last_t is not None and t < self.last_t:
            raise ValueError('Camera cannot cross a rollout clock reset')
        if self.last_t == t:
            return dict(self.last_result)
        root = np.asarray(scalar(record['root_state_world'])[:3], dtype=float)
        local = np.asarray(scalar(record.get('root_local_m', root.tolist())), dtype=float)
        if not np.isfinite(root).all():
            raise ValueError('Nonfinite native root camera readback')
        dt = 0. if self.last_t is None else t-self.last_t
        if self.filtered_root is None:
            self.filtered_root = root.copy()
        else:
            self.filtered_root += (-math.expm1(-dt/self.tau))*(root-self.filtered_root)
        phase = scalar(record.get('task_diagnostics', {}).get('phase', -1))
        if self.walk_start is None and phase >= 4:
            self.walk_start = t
        w = smooth((t-self.walk_start)/2.) if self.walk_start is not None else 0.
        eye = (1.-w)*INITIAL_EYE+w*WALK_EYE
        look = (1.-w)*INITIAL_LOOK+w*self.filtered_root
        focal = 24.-3.*w
        chair = record.get('human_response', {}).get('dynamic_chair', {}).get('position_w_m')
        distance = float(np.linalg.norm(root[:2]-np.asarray(chair)[:2])) if chair is not None else None
        if (self.final_start is None and self.walk_start is not None and distance is not None
                and distance < 1.15 and local[0] > 1.55 and local[1] < .55):
            self.final_start = t
        f = smooth((t-self.final_start)/3.) if self.final_start is not None else 0.
        eye = (1.-f)*eye+f*FINAL_EYE
        look = (1.-f)*look+f*FINAL_LOOK
        focal = (1.-f)*focal+f*21.
        result = {'eye': eye.tolist(), 'look': look.tolist(), 'focal_length_mm': float(focal),
                  'time_s': t, 'metadata': {'render_only': True, 'body_state_writes': False,
                    'walk_start_time_s': self.walk_start, 'walk_blend': w, 'walk_transition_s': 2.,
                    'final_start_time_s': self.final_start, 'final_blend': f, 'final_transition_s': 3.,
                    'root_look_lowpass_tau_s': self.tau, 'measured_root_world_m': root.tolist(),
                    'filtered_root_world_m': self.filtered_root.tolist(), 'robot_chair_xy_distance_m': distance,
                    'interpolation': 'quintic continuous camera blend; no cut',
                    'horizontal_aperture_mm': 36.}}
        self.last_t, self.last_result = t, result
        return dict(result)
