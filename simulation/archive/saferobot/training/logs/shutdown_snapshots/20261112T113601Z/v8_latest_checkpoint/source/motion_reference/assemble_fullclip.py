"""Assemble a sourced kinematic delivery reference; never a physics success."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from manipulation.kinematics import StandardG1Kinematics
from .motionbricks_cpu import ROOT,sha256
from .geometry import collision_points,world_points,wrist_overlap

TEACHER=ROOT/'training/logs/seed_validation/servo_scope_success_01'


def transform(pose):
    result=np.eye(4);result[:3,3]=pose[:3];result[:3,:3]=Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix();return result


def pose(matrix):
    q=Rotation.from_matrix(matrix[:3,:3]).as_quat();return np.r_[matrix[:3,3],q[3],q[:3]]


def sample_qpos(qpos,times):
    old=np.arange(len(qpos))/30.;out=np.empty((len(times),36))
    for c in list(range(3))+list(range(7,36)):out[:,c]=np.interp(times,old,qpos[:,c])
    out[:,3:7]=Slerp(old,Rotation.from_quat(qpos[:,3:7]))(np.clip(times,old[0],old[-1])).as_quat()
    return out


def derivatives(positions,quaternions,dt=.02):
    velocity=np.gradient(positions,dt,axis=0)
    rotations=Rotation.from_quat(quaternions[:,[1,2,3,0]])
    increment=(rotations[1:]*rotations[:-1].inv()).as_rotvec()/dt
    omega=np.empty_like(positions);omega[0]=increment[0];omega[-1]=increment[-1]
    omega[1:-1]=(increment[:-1]+increment[1:])/2
    return velocity,omega


def smooth(t):return t*t*(3-2*t)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--assets',type=Path,default=Path(__file__).with_name('assets'))
    args=parser.parse_args();assets=args.assets.resolve()
    report=json.loads((TEACHER/'report.json').read_text());teacher=np.load(TEACHER/'trace.npz',allow_pickle=False)
    route=np.load(assets/'generated_route30.npz',allow_pickle=False);generation=json.loads((assets/'generated_route30.manifest.json').read_text())
    names=report['joint_names'];upper_names=report['upper_joint_order'];upper_ids=[names.index(n) for n in upper_names]
    model_names=route['joint_names'].tolist();model_ids=[names.index(n) for n in model_names]
    kin=StandardG1Kinematics();points=collision_points(kin)
    hard=np.array([[kin.joints[n].lower,kin.joints[n].upper] for n in names]);held=teacher['joint_pos'][-1].astype(float)
    preload=teacher['upper_target'][-1].astype(float)-held[upper_ids]
    root0=transform(teacher['root_state_w'][-1,:7]);bottle0=[transform(x) for x in teacher['bottle_pose_w'][-1]]
    relative_bottles=[np.linalg.inv(root0)@b for b in bottle0]
    held_q=dict(zip(names,held));palm_relative=[]
    for side,b in zip(('left','right'),bottle0):
        palm=root0@kin.body_pose(side+'_hand_palm_link',held_q)
        palm_relative.append(np.linalg.inv(palm)@b)
    kin.grasp_offsets={side:palm_relative[i][:3,3].copy() for i,side in enumerate(('left','right'))}
    foot_names=['left_ankle_roll_link','right_ankle_roll_link']
    # Keep accepted MB root/legs, project horizontal excursions onto each
    # measured route segment, and document that change separately from raw MB.
    raw=route['qpos'].astype(float).copy();projection=[]
    for segment in generation['segments']:
        a,b=segment['start_frame30'],segment['end_frame30']+1
        start=np.array(segment['start_root_xy']);end=np.array(segment['target_root_xy']);delta=end-start
        before=raw[a:b,:2].copy()
        if np.linalg.norm(delta)<1e-8:raw[a:b,:2]=end
        else:
            fraction=np.clip((raw[a:b,:2]-start)@delta/(delta@delta),0,1)
            raw[a:b,:2]=start+fraction[:,None]*delta
        projection.extend(np.linalg.norm(before-raw[a:b,:2],axis=-1).tolist())
    v=np.gradient(raw[:,:3],1/30.,axis=0);yaw=np.unwrap(Rotation.from_quat(raw[:,3:7]).as_euler('xyz')[:,2])
    local=Rotation.from_euler('z',yaw).inv().apply(v);wz=np.gradient(yaw,1/30.)
    ratio=max(np.max(abs(local[:,0]))/.32,np.max(abs(local[:,1]))/.18,np.max(abs(wz))/.55,1.)*1.05
    duration=(len(raw)-1)/30.*ratio;count=math.ceil(duration*50)+1
    sampled=sample_qpos(raw,np.linspace(0,(len(raw)-1)/30.,count))
    print('ASSEMBLY carry frames',count,'retime',ratio,flush=True)
    q_carry=np.repeat(held[None],count,axis=0)
    # Upper-body/finger carry pose remains the real held physical state.
    # The MB lower template is retained for visualization; leg tracking is optional.
    for c,name in enumerate(model_names):
        if name not in upper_names:q_carry[:,names.index(name)]=sampled[:,7+c]
    q_carry=np.clip(q_carry,hard[:,0],hard[:,1])
    roots=np.c_[sampled[:,:3],sampled[:,6],sampled[:,3:6]]
    floor_corrections=[];foot_min=[];ankles=[]
    for i in range(count):
        q=dict(zip(names,q_carry[i]));R=Rotation.from_quat(roots[i,[4,5,6,3]]).as_matrix()
        foot=[world_points(kin,points,body,q,roots[i,:3],R) for body in foot_names]
        lowest=min(x[:,2].min() for x in foot);correction=-lowest
        roots[i,2]+=correction;floor_corrections.append(correction)
        foot_min.append(min(x[:,2].min()+correction for x in foot))
        ankles.append([((kin.body_pose(body,q)[:3,3]@R.T)+roots[i,:3]).tolist() for body in foot_names])
    bottles=[]
    for root in roots:
        T=transform(root);bottles.append([pose(T@b) for b in relative_bottles])
    bottles=np.asarray(bottles)
    # Broad obstacle clearance is checked from oriented cylinder extents below.
    prefix=len(teacher['step']);q=[*teacher['joint_pos']];r=[*teacher['root_state_w'][:,:7]];b=[*teacher['bottle_pose_w']]
    motors=[*teacher['upper_target']];phases=[{'settle':0,'pregrasp':0,'approach':0,'close':1,'lift':2}[str(x)] for x in teacher['phase']]
    sources=['physical_teacher']*prefix;commands=[*teacher['action'][:,0,31:35]]
    for i in range(1,count):
        q.append(q_carry[i]);r.append(roots[i]);b.append(bottles[i]);motors.append(np.clip(q_carry[i,upper_ids]+preload,hard[upper_ids,0],hard[upper_ids,1]))
        phases.append(3);sources.append('derived_MotionBricks_root_legs_teacher_held_upper');commands.append([0,0,0,1])
    place_start=len(q);root_final=np.asarray(r[-1]);q_final=np.asarray(q[-1]);bottle_final=np.asarray(b[-1])
    def append(frame_q,frame_b,phase,source,preload_weight=None):
        motor=frame_q[upper_ids]+preload
        if preload_weight is not None:
            for ui,name in enumerate(upper_names):
                if '_hand_' in name:motor[ui]=frame_q[names.index(name)]+preload[ui]*preload_weight
        q.append(frame_q.copy());r.append(root_final.copy());b.append(frame_b.copy());motors.append(np.clip(motor,hard[upper_ids,0],hard[upper_ids,1]))
        phases.append(phase);sources.append(source);commands.append([0,0,0,1])
    for _ in range(50):append(q_final,bottle_final,4,'derived_arrival_standstill')
    course=generation['course'];goals=np.asarray(course['place_goals']);initial_b=[transform(x) for x in bottle_final]
    goal_matrices=[]
    for i in range(2):
        T=initial_b[i].copy();T[:3,3]=goals[i];heading=Rotation.from_matrix(T[:3,:3]).as_euler('xyz')[2]
        T[:3,:3]=Rotation.from_euler('z',heading).as_matrix();goal_matrices.append(T)
    root_inverse=np.linalg.inv(transform(root_final));ik_log=[]
    def solve_bottles(frame_b,seed,tag):
        state=dict(zip(names,seed));result=seed.copy()
        for i,side in enumerate(('left','right')):
            desired=transform(frame_b[i]);desired_palm=desired@np.linalg.inv(palm_relative[i])
            local=root_inverse@desired_palm
            grasp_local=(root_inverse@desired)[:3,3]
            solved=kin.solve_arm(side,grasp_local,seed=state,desired_rotation=local[:3,:3],max_nfev=250)
            state.update(solved.joints)
            for name,value in solved.joints.items():result[names.index(name)]=value
            ik_log.append(dict(tag=tag,side=side,success=solved.success,position_error_m=solved.position_error_m,
                               orientation_error_degrees=solved.orientation_error_degrees))
        return np.clip(result,hard[:,0],hard[:,1])
    key_q=[q_final.copy()];key_b=[bottle_final.copy()]
    for k in range(1,17):
        weight=smooth(k/16);poses=[]
        for i in range(2):
            T=initial_b[i].copy();T[:3,3]=(1-weight)*initial_b[i][:3,3]+weight*goals[i]
            T[:3,:3]=Slerp([0,1],Rotation.from_matrix([initial_b[i][:3,:3],goal_matrices[i][:3,:3]]))([weight]).as_matrix()[0]
            poses.append(pose(T))
        poses=np.asarray(poses);key_q.append(solve_bottles(poses,key_q[-1],f'place_{k}'));key_b.append(poses)
    for f in range(1,201):
        u=f/200*16;a=min(15,int(u));mix=u-a
        frame_q=(1-mix)*key_q[a]+mix*key_q[a+1];frame_b=(1-mix)*key_b[a]+mix*key_b[a+1]
        for side in range(2):
            frame_b[side,3:]=Slerp([0,1],Rotation.from_quat(np.asarray([key_b[a][side,3:],key_b[a+1][side,3:]])[:,[1,2,3,0]]))([mix]).as_quat()[0][[3,0,1,2]]
        append(frame_q,frame_b,4,'derived_table_place_IK')
    q_place=np.asarray(q[-1]);b_place=np.asarray(b[-1]);finger_ids=[i for i,n in enumerate(names) if '_hand_' in n]
    for f in range(1,76):
        mix=smooth(f/75);frame_q=q_place.copy();frame_q[finger_ids]*=1-mix
        append(frame_q,b_place,5,'derived_finger_release',preload_weight=1-mix)
    q_open=np.asarray(q[-1]);retreat_q=[q_open.copy()]
    # Move open palms toward the robot and upward, without moving the bottles.
    for k in range(1,9):
        mix=smooth(k/8);virtual_b=b_place.copy();direction=Rotation.from_quat(root_final[[4,5,6,3]]).apply([-.15,0,.06])
        virtual_b[:,:3]+=direction*mix;retreat_q.append(solve_bottles(virtual_b,retreat_q[-1],f'retreat_{k}'))
    for f in range(1,76):
        u=f/75*8;a=min(7,int(u));mix=u-a;frame_q=(1-mix)*retreat_q[a]+mix*retreat_q[a+1]
        append(frame_q,b_place,5,'derived_hand_retreat',preload_weight=0.)
    for _ in range(125):append(np.asarray(q[-1]),b_place,5,'derived_release_settle_platform',preload_weight=0.)
    q=np.asarray(q);r=np.asarray(r);b=np.asarray(b);motors=np.asarray(motors);phases=np.asarray(phases,np.int8);sources=np.asarray(sources)
    qvel=np.gradient(q,.02,axis=0);qvel[:prefix]=teacher['joint_vel']
    root_v,root_w=derivatives(r[:,:3],r[:,3:]);root_state=np.c_[r,root_v,root_w];root_state[:prefix]=teacher['root_state_w']
    bottle_states=np.empty((len(q),2,13))
    for side in range(2):
        lin,ang=derivatives(b[:,side,:3],b[:,side,3:]);bottle_states[:,side]=np.c_[b[:,side],lin,ang]
        bottle_states[:prefix,side,7:10]=teacher['bottle_lin_vel_w'][:,side];bottle_states[:prefix,side,10:13]=teacher['bottle_ang_vel_w'][:,side]
    commands=np.asarray(commands,float)
    carry=phases==3;root_rotation=Rotation.from_quat(r[:,[4,5,6,3]]);local_v=root_rotation.inv().apply(root_v)
    commands[carry,:2]=local_v[carry,:2]/[.35,.20];commands[carry,2]=root_w[carry,2]/.60
    arrays=dict(fps=np.array(50.),time_s=np.arange(len(q))*.02,joint_names=np.asarray(names),joint_pos=q.astype(np.float32),
        joint_vel=qvel.astype(np.float32),root_state_local=root_state.astype(np.float32),root_pos=r[:,:3].astype(np.float32),
        root_quat_wxyz=r[:,3:].astype(np.float32),bottle_states_local=bottle_states.astype(np.float32),bottle_pos=b[:,:,:3].astype(np.float32),
        bottle_quat_wxyz=b[:,:,3:].astype(np.float32),phase=phases,upper_motor_targets=motors.astype(np.float32),
        upper_joint_names=np.asarray(upper_names),segment_source=sources,lower_commands_normalized=commands.astype(np.float32),
        object_names=np.asarray(['left','right']))
    if any(value.dtype.kind in 'fc' and not np.isfinite(value).all() for value in arrays.values()):raise RuntimeError('Nonfinite full reference')
    hard_violation=bool(((q[prefix:]<hard[:,0]-1e-5)|(q[prefix:]>hard[:,1]+1e-5)).any())
    teacher_overshoot=float(np.maximum(hard[:,0]-q[:prefix],q[:prefix]-hard[:,1]).max())
    motor_limits_passed=bool(((motors>=hard[upper_ids,0]-1e-5)&(motors<=hard[upper_ids,1]+1e-5)).all())
    # Kinematic obstacle diagnostics retain the known wrist-shell hazard check.
    wrist_events=[]
    for i in range(prefix,len(q),25):
        events=wrist_overlap(kin,points,dict(zip(names,q[i])))
        for event in events:wrist_events.append(dict(frame=i,**event))
    carry_bottom=[]
    for i in np.flatnonzero(carry):
        up=Rotation.from_quat(b[i,:, [4,5,6,3]] if False else b[i,:,3:][:,[1,2,3,0]]).as_matrix()[:,:,2]
        half=.1075*abs(up[:,2])+.032*np.sqrt(np.maximum(0,1-up[:,2]**2))
        carry_bottom.append((b[i,:,2]-half).tolist())
    quality=dict(all_finite=True,hard_joint_limits_passed=not hard_violation and motor_limits_passed,
        derived_joint_reference_hard_limits_passed=not hard_violation,motor_target_hard_limits_passed=motor_limits_passed,
        preserved_physical_teacher_measured_stop_overshoot_max_rad=teacher_overshoot,
        maximum_abs_joint_velocity_rad_s=float(abs(qvel).max()),maximum_arm_ik_error_m=max(x['position_error_m'] for x in ik_log),
        arm_ik_failed_keyframes=[x for x in ik_log if not x['success']],known_wrist_shell_convex_overlap_events=wrist_events,
        root_xy_projection_maximum_m=max(projection),carry_retime_factor=ratio,
        foot_floor_projection_maximum_abs_m=float(max(abs(np.asarray(floor_corrections)))),
        derived_carry_minimum_foot_collision_point_z_m=float(min(foot_min)),
        carry_minimum_bottle_bottom_z_m=np.min(carry_bottom,axis=0).tolist(),sofa_top_z_m=.7889,
        carry_clearance_over_sofa_passed=bool(np.min(carry_bottom)>.8189),
        carry_max_abs_body_command_normalized=np.max(abs(commands[carry,:3]),axis=0).tolist(),
        operation_translation_yaw_commands_zero=bool((commands[~carry,:3]==0).all()),
        leg_joint_tracking_enabled=False,leg_reference='MB walk template retained; AGILE controls physical leg motions',
        physical_validation_performed=False)
    passed=quality['hard_joint_limits_passed'] and quality['carry_clearance_over_sofa_passed'] and not quality['arm_ik_failed_keyframes'] and not wrist_events
    output=assets/'full_delivery_reference.npz';np.savez_compressed(output,**arrays)
    natural=dict(source='validated_teacher_first_post_control_step',source_frame_index=0,source_control_step=1,
        grasp_flags=teacher['grasp_flags'][0].tolist(),table_support=teacher['table_support'][0].tolist())
    generation['raw_input_files']=[dict(x) for x in generation['raw_input_files']];generation['raw_output_files']=[dict(x) for x in generation['raw_output_files']]
    manifest=dict(schema_version=1,npz_sha256=sha256(output),status='kinematic_reference_not_physics_validated',
        quality_status='basic_checks_passed' if passed else 'diagnostic_reference_requires_review',contains_generated_motion=True,
        full_delivery_success=False,demonstration_eligible=False,fps=50.,frame_count=len(q),duration_s=(len(q)-1)/50.,
        natural_start=natural,generation=generation,quality_checks=quality,
        phase_names=['approach','grasp','lift','carry','place','release'],
        phase_frame_counts={str(i):int(np.sum(phases==i)) for i in range(6)},
        source_teacher=dict(report=str(TEACHER/'report.json'),report_sha256=sha256(TEACHER/'report.json'),
            trace=str(TEACHER/'trace.npz'),trace_sha256=sha256(TEACHER/'trace.npz'),frame_count=prefix,scope='stage0_grasp_lift_only'),
        field_conventions=dict(quaternion_order='wxyz',positions='env-local world axes, metres',velocities='world axes; derived finite differences outside actual teacher prefix',
            joint_angles='radians, explicit joint_names',upper_motor_targets='actual teacher motor preload retained; derived qref plus source motor-minus-actual-q bias; finger bias fades on release'),
        derived_operations=['30→50Hz linear joint/root-position sampling and quaternion Slerp',
            'Measured route-line rootXY projection; per-frame rootZ offset using actual USD foot collision geometry',
            'Carry upper/finger pose from real held837; MB lower template retained but leg tracking not required',
            'Place/retreat arm IK keyframes, interpolated qref; no actual object state constraint',
            'Reference bottles follow source hand-relative transform during carry, then table goals during placement; rollout must simulate bottles freely'],
        leg_tracking_enabled=False,terminal_release_platform_seconds=2.5,ik_keyframes=ik_log)
    (assets/'full_delivery_reference.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('FULLCLIP_COMPLETE',json.dumps(dict(path=str(output),frames=len(q),duration_s=manifest['duration_s'],quality=manifest['quality_status'],checks=quality)),flush=True)


if __name__=='__main__':main()
