"""Measured, continuous native-camera dolly for the complete contact sequence.

Same API as cinematic_camera: CinematicCamera().sample(postphysics_record).
The initial grasp/walk plan is unchanged. At the measured final-turn approach,
smoothly move the actual camera toward its existing look point: approximately
17% greater subject scale, with the same lens/aperture and no image cropping.
No USD, rendering, body, scene or controller calls occur in this module.
"""
import math
import numpy as np

from cinematic_camera import (CinematicCamera as _WideCamera, scalar, smooth,
                              FINAL_EYE as _OLD_FINAL_EYE, FINAL_LOOK as _OLD_FINAL_LOOK)

MAGNIFICATION = 1.17
DOLLY_TRANSITION_S = 2.5
# Stay on the aisle side of the real desk so its top does not hide G1's fallen
# torso. The wall and every piece of furniture remain physically/render visible.
FINAL_EYE = np.array([1.45, 2.30, 2.60])
FINAL_LOOK = np.array([1.80, -.05, .58])


class CinematicCamera:
    def __init__(self, look_time_constant_s=.30):
        self.wide = _WideCamera(look_time_constant_s)
        self.close_start = None
        self.close_reason = None
        self.last_t = None
        self.last_result = None

    def sample(self, record):
        t = float(record['simulated_seconds'])
        if self.last_t is not None and t < self.last_t:
            raise ValueError('Camera cannot cross a rollout clock reset')
        if t == self.last_t:
            return dict(self.last_result)
        result = self.wide.sample(record)
        phase = scalar(record.get('task_diagnostics', {}).get('phase', -1))
        root = np.asarray(scalar(record['root_state_world'])[:3], dtype=float)
        local = np.asarray(scalar(record.get('root_local_m', root.tolist())), dtype=float)
        yaw = float(scalar(record.get('root_yaw_rad', 0.)))
        if not math.isfinite(yaw) or not np.isfinite(local).all():
            raise ValueError('Nonfinite measured final-turn camera inputs')
        distance = result['metadata']['robot_chair_xy_distance_m']
        floor = record.get('delivery', {}).get('floor', {})
        floor_started = floor.get('trigger_time_s') is not None
        measured_turn = (phase >= 4 and self.wide.final_start is not None and
                         distance is not None and distance < 1.10 and
                         1.55 < local[0] < 2.20 and -.10 < local[1] < .40 and
                         abs(yaw) >= 1.30)
        if self.close_start is None and (measured_turn or floor_started):
            self.close_start = t
            self.close_reason = 'measured_final_turn_approach' if measured_turn else 'actual_floor_trigger_fallback'
        blend = smooth((t-self.close_start)/DOLLY_TRANSITION_S) if self.close_start is not None else 0.
        final_blend = result['metadata']['final_blend']
        eye = np.asarray(result['eye'])+final_blend*(FINAL_EYE-_OLD_FINAL_EYE)
        look = np.asarray(result['look'])+final_blend*(FINAL_LOOK-_OLD_FINAL_LOOK)
        # One continuous optical-axis dolly. No lens change, digital crop,
        # time-based shot cut, visibility change or altered physical state.
        distance_fraction = (1.-blend)+blend/MAGNIFICATION
        result['eye'] = (look+distance_fraction*(eye-look)).tolist()
        result['look'] = look.tolist()
        result['metadata'] = dict(result['metadata'],
            camera_revision='v2_measured_contact_dolly',
            close_start_time_s=self.close_start, close_activation_reason=self.close_reason,
            close_blend=blend, close_transition_s=DOLLY_TRANSITION_S,
            nominal_subject_scale=1./distance_fraction,
            final_nominal_magnification=MAGNIFICATION,
            camera_to_look_distance_fraction=distance_fraction,
            wide_eye_world_m=eye.tolist(),
            final_wide_eye_world_m=FINAL_EYE.tolist(),
            final_look_world_m=FINAL_LOOK.tolist(),
            lens_or_aperture_zoom=False, digital_crop=False, wall_visibility_writes=False,
            framing_scope='Complete G1, seated person and chair; CPU checked on continuous07, new native framing still requires inspection')
        self.last_t,self.last_result=t,result
        return dict(result)
