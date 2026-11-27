"""Transform the measured office route into the training robot's start frame."""
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def course_data(sofa_offset=0.):
    manifest=json.loads((ROOT/'completed_scene/scene_manifest.json').read_text())
    plan=json.loads((ROOT/'completed_scene/delivery_plan.json').read_text())
    setup=manifest['manipulation_setup'];origin=setup['position_m'];yaw=math.radians(setup['yaw_degrees'])
    c,s=math.cos(yaw),math.sin(yaw)
    def point(p):
        x,y=p[0]-origin[0],p[1]-origin[1]
        return [c*x+s*y,-s*x+c*y,p[2]]
    waypoints=[]
    for w in plan['waypoints']:
        p=point(w['position_m']);p[2]=.72
        # Increase only the sofa-end aisle centre, half of the training-only
        # outward sofa displacement. Final stage offset is exactly zero.
        if w['name'] in ('approach_sofa_aisle','turn_along_sofa','pass_sofa_front','turn_behind_desk'):
            p[1]+=sofa_offset/2
        waypoints.append([*p,w['yaw_rad']-yaw])
    goals={t['hand']:point(t['bottle_root_m']) for t in plan['place_targets']}
    return {'waypoints':waypoints,'place_goals':[goals['left'],goals['right']],
            'final_base':waypoints[-1][:3], 'initial_base_world':origin,
            'initial_yaw_world':yaw,'table_center': [.86,-.5635984342,.7508959536],
            'sofa_center':[1.787,1.3284+sofa_offset,.39445],
            'source_scene_sha256':plan['scene_sha256']}
