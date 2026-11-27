#!/usr/bin/env python3
"""Generate named upper-body IK pose seeds for the official G1.

These poses initialize tracking/curriculum targets. They are not a successful
free-base demonstration and must not be used as evidence of locomotion success.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from .kinematics import StandardG1Kinematics, DEFAULT_STANDARD_ASSET
from .joint_mapping import VELOCITY_HEIGHT_UPPER_31
from .grasp_frames import seed_grasp_offsets


def generate(kin,base_height=.73,bottle_center_z=.8844):
    q=dict.fromkeys(kin.movable_names,0.)
    for side in ('left','right'):
        q.update({f'{side}_hip_pitch_joint':-.1,f'{side}_knee_joint':.3,
                  f'{side}_ankle_pitch_joint':-.2})
    bottle_z=bottle_center_z-base_height
    points={'pregrasp':(.37,.16,bottle_z+.030),
            'approach':(.46,.16,bottle_z),
            'close':(.46,.16,bottle_z),
            'lift':(.46,.16,bottle_z+.15),
            'carry':(.38,.18,.35),
            'place':(.46,.16,bottle_z),
            'release':(.46,.16,bottle_z),
            'retreat':(.37,.16,bottle_z+.030)}
    phases=[]
    for name,(forward,lateral,height) in points.items():
        arms={}
        for side,sign in [('left',1),('right',-1)]:
            result=kin.solve_arm(side,[forward,sign*lateral,height],seed=q,
                                  desired_rotation=np.eye(3),max_nfev=400)
            if not result.success:
                raise RuntimeError(f'{name}/{side}: {result.as_dict()}')
            q.update(result.joints)
            arms[side]=result.as_dict()
        closure=1. if name in ('close','lift','carry','place') else 0.
        q.update(kin.finger_pose('left',closure));q.update(kin.finger_pose('right',closure))
        phases.append(dict(name=name,duration_s=3.0,
                           upper_targets_rad={n:q[n] for n in VELOCITY_HEIGHT_UPPER_31},
                           grasp_targets_pelvis_m={'left':[forward,lateral,height],
                                                   'right':[forward,-lateral,height]},
                           finger_closure_seed=closure,ik=arms))
    return dict(schema_version=1,robot='Official NVIDIA G1 with ThreeFinger/Dex3-1 variants',
                body_dof=29,finger_dof=14,upper_controlled_dof=31,lower_wbc_dof=12,
                quaternion_convention='wxyz (Isaac Lab 2.3)',
                position_frame='pelvis',angle_unit='radians',
                assumed_base_height_m=base_height,assumed_settled_bottle_center_z_m=bottle_center_z,
                bottle_radius_m=.032,bottle_half_height_m=.1075,
                grasp_offsets_palm_m={s:kin.grasp_offset(s).tolist() for s in ('left','right')},
                official_hand_actuator=dict(stiffness=2.,damping=.2,effort_limit_nm=.76),
                rest_fk_maximum_matrix_error=kin.validate_rest_frames()['maximum_matrix_error'],
                phases=phases,
                status='kinematic_seed_only_not_a_successful_demonstration',
                required_validation=['Assigned-bottle fingertip contacts and no table collision',
                    'Both bottles lifted and retained using official hand torque limits',
                    'Free-base WBC stability while taking these upper-body targets',
                    'No contact with furniture while navigating and turning',
                    'Both bottles released and settled at final tabletop goals'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',type=Path,default=DEFAULT_STANDARD_ASSET)
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('standard_grasp_seed.json'))
    parser.add_argument('--base-height',type=float,default=.73)
    parser.add_argument('--grasp-config',type=Path,help='Explicit shared palm offsets and contact-calibration provenance JSON.')
    args=parser.parse_args()
    config=None
    if args.grasp_config:
        if args.output.resolve()==Path(__file__).with_name('standard_grasp_seed.json').resolve():
            parser.error('Calibrated frames require an explicit different --output; preserve the original seed.')
        config=json.loads(args.grasp_config.read_text())
    kin=StandardG1Kinematics(args.asset,grasp_offsets=None if config is None else seed_grasp_offsets(config))
    report=generate(kin,args.base_height)
    report['asset']=str(args.asset)
    report['asset_root_sha256']=hashlib.sha256(args.asset.read_bytes()).hexdigest()
    if config is not None:
        report['grasp_frame_calibration']=config
        report['calibration_config_file']=str(args.grasp_config.resolve())
        report['calibration_config_sha256']=hashlib.sha256(args.grasp_config.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report,indent=2))
    print(f'Wrote {len(report["phases"])} kinematic seed phases to {args.output}')


if __name__=='__main__':main()
