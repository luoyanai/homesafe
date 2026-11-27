"""Run the real MotionBricks model through the measured office root waypoints."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .motionbricks_cpu import MotionBricksCPU, ROOT, sha256

TEACHER = ROOT/'training/logs/seed_validation/servo_scope_success_01'


def teacher_context(model_names):
    report = json.loads((TEACHER/'report.json').read_text())
    data = np.load(TEACHER/'trace.npz',allow_pickle=False)
    samples = data['time_s'][-1] - np.arange(3,-1,-1)/30.
    context = np.zeros((4,36),np.float32)
    for column in range(3):context[:,column]=np.interp(samples,data['time_s'],data['root_state_w'][:,column])
    root_xyzw = data['root_state_w'][:,[4,5,6,3]]
    context[:,3:7] = Slerp(data['time_s'],Rotation.from_quat(root_xyzw))(samples).as_quat()
    for column,name in enumerate(model_names):
        context[:,7+column] = np.interp(samples,data['time_s'],data['joint_pos'][:,report['joint_names'].index(name)])
    return context


def subdivide(start,end):
    distance = np.linalg.norm(np.asarray(end[:2])-start[:2])
    angle = math.atan2(math.sin(end[3]-start[3]),math.cos(end[3]-start[3]))
    count = max(1,math.ceil(distance/.30),math.ceil(abs(angle)/.45))
    return [np.array([start[0]+f*(end[0]-start[0]),start[1]+f*(end[1]-start[1]),
                       start[2]+f*(end[2]-start[2]),start[3]+f*angle]) for f in np.arange(1,count+1)/count]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=Path(__file__).with_name('assets'))
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--walk-targets',action='store_true',help='Condition target leg poses on the official walk sample, rather than repeated standing legs.')
    args=parser.parse_args();assets=args.assets.resolve();assets.mkdir(parents=True,exist_ok=True)
    engine=MotionBricksCPU(assets/'raw'/('walk' if args.walk_targets else ''),threads=args.threads,artifact_root=assets)
    from dual_bottle.course import course_data
    course=course_data(0.)
    context=teacher_context(engine.joint_names)
    nominal=context[-1].copy()
    walk_path=ROOT/'training/vendor/MotionBricks/assets/motions/unitree_g1/locomotion/bs_1d_linear/Neutral_walk_forward_002__A057.csv'
    walk=np.loadtxt(walk_path,delimiter=',',skiprows=1) if args.walk_targets else None
    yaw=float(Rotation.from_quat(nominal[3:7]).as_euler('xyz')[2])
    start=np.array([*nominal[:3],yaw]);points=[]
    for waypoint in course['waypoints']:
        # Preserve the validated stand height as the keypose height. The model
        # can generate its own root-height variation between these endpoints.
        target=np.array([waypoint[0],waypoint[1],nominal[2],waypoint[3]])
        if np.linalg.norm(target[:2]-start[:2])<1e-5 and abs(math.atan2(math.sin(target[3]-start[3]),math.cos(target[3]-start[3])))<1e-5:continue
        points.extend(subdivide(start,target));start=target
    all_q=[];all_contacts=[];all_ids=[];segments=[]
    for index,point in enumerate(points):
        target=nominal.copy();target[:3]=point[:3];target[3:7]=Rotation.from_euler('z',point[3]).as_quat()
        targets=target[None]
        if args.walk_targets and index<len(points)-1:
            targets=np.repeat(target[None],4,axis=0)
            delta=point[:2]-context[-1,:2];distance=np.linalg.norm(delta)
            yaw_delta=math.atan2(math.sin(point[3]-float(Rotation.from_quat(context[-1,3:7]).as_euler('xyz')[2])),
                                 math.cos(point[3]-float(Rotation.from_quat(context[-1,3:7]).as_euler('xyz')[2])))
            direction=delta/max(distance,1e-8)
            reverse=-1 if np.dot(direction,[math.cos(point[3]),math.sin(point[3])])<-.5 else 1
            for k in range(4):
                row=240+(index*96+reverse*k*4)%600
                targets[k,7:19]=np.deg2rad(walk[row,7:19])
                if distance>.01:targets[k,:2]+=direction*.22*k/30.
                elif abs(yaw_delta)>.01:targets[k,3:7]=Rotation.from_euler('z',point[3]+np.sign(yaw_delta)*.25*k/30.).as_quat()
        generated,contacts,info=engine.generate(context,targets,f'route_{index:03d}',tokens=16)
        # Adjacent generated endpoints coincide; retain one copy in the clip.
        start_index=len(all_q)
        keep=slice(None) if index==0 else slice(1,None)
        all_q.extend(generated[keep]);all_contacts.extend(contacts[keep]);all_ids.extend([index]*len(generated[keep]))
        segments.append(dict(index=index,start_frame30=start_index,end_frame30=len(all_q)-1,
            start_root_xy=context[-1,:2].tolist(),target_root_xy=point[:2].tolist(),target_yaw_rad=float(point[3]),
            inference=info))
        context=generated[-4:].copy()
    route=np.asarray(all_q,np.float32)
    route_path=assets/'generated_route30.npz'
    np.savez_compressed(route_path,qpos=route,foot_contacts=np.asarray(all_contacts,np.float32),
                        segment=np.asarray(all_ids,np.int32),joint_names=np.asarray(engine.joint_names),fps=np.array(30.))
    manifest=dict(**engine.metadata,requests=engine.records,segments=segments,route_file=route_path.name,
        route_sha256=sha256(route_path),route_source='measured original-room waypoints; no widened sofa curriculum',
        course=course,teacher_report_sha256=sha256(TEACHER/'report.json'),teacher_trace_sha256=sha256(TEACHER/'trace.npz'),
        context_resampling='Actual teacher final100ms linearly sampled at30Hz; root quaternion Slerp; derived input preparation',
        status='actual_onnx_generated_route_kinematic_not_physics_validated')
    manifest['target_pose_preparation']=('Official120Hz walk CSV leg angles sampled at30Hz, with derived root target placement/velocity; upper targets remain carry posture. These are conditions, not substituted model outputs.' if args.walk_targets else 'Repeated standing target poses')
    if args.walk_targets:manifest['target_pose_sample']=dict(path=str(walk_path),sha256=sha256(walk_path),license='assets/motions/LICENSE.txt: NVIDIA sample data for evaluating/testing NVIDIA technologies')
    (assets/'generated_route30.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('GENERATED_ROUTE_COMPLETE',json.dumps(dict(frames=len(route),requests=len(segments),path=str(route_path))),flush=True)


if __name__=='__main__':main()
