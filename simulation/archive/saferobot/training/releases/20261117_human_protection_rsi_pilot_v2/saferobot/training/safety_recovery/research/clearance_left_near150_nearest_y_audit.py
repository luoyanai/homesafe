"""Offline final observed stance nearestpoint position/6D IK; no controls."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from model70_arm_kinematics_audit import FK,REF,PARTS
p=Path('/home/ly/saferobot/training/logs/safety_recovery/support_recovery_targeted_20261116/clearance_left_near150_cpu1/physical_trace.jsonl');ds=[json.loads(l) for l in p.read_text().splitlines()];d=[d for d in ds if 'joint_q'in d][-1];ref=json.loads(REF.read_text());names=ref['robot']['joint_names'];q=dict(zip(names,d['joint_q']));fk=FK();body=fk.all(d['root13'],q);actual=np.array([q['left_'+x+'_joint'] for x in PARTS]);chain=[fk.byname['left_'+x+'_joint'] for x in PARTS];fixed=next(j for j in fk.joints if j['a']=='left_wrist_yaw_link' and j['b']=='left_hand_palm_link');torso=body['torso_link'];lo=np.array([j['limits'][0] for j in chain]);hi=np.array([j['limits'][1] for j in chain]);target=Rotation.from_quat([0,2**-.5,2**-.5,0]).as_matrix()
def hand(x):
 m=torso.copy()
 for j,a in zip(chain,x):
  r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(j['axis']*a).as_matrix();m=m@j['t0']@r@j['t1inv']
 return m@fixed['t0']@fixed['t1inv']
h=1e-5;J=np.column_stack([(hand(actual+np.eye(7)[i]*h)[:3,3]-hand(actual-np.eye(7)[i]*h)[:3,3])/(2*h) for i in range(7)]);out={'schema':'clearance_left_near150_nearest_y_offline_v1','observed_time_s':d['elapsed_s'],'root_xyz':d['root13'][:3],'left_palm':d['palm_xyz'][0],'left_shoulder':body['left_shoulder_pitch_link'][:3,3].tolist(),'actual_left_q':actual.tolist(),'limit_margins':np.minimum(actual-lo,hi-actual).tolist(),'position_J_singular_values':np.linalg.svd(J,compute_uv=False).tolist(),'cases':[]}
for x in [1.35894255,1.38894255]:
 for y in [.12,.32,.39]:
  for z in [.8968959536,.7971959536]:
   g=np.array([x,y,z]);sol=[]
   for seed in [actual,np.zeros(7),[0,.1,0,.2,0,0,0]]:
    xx,pos,error,_,_=fk.arm_solver(d['root13'],q,'left',g,seed);sol.append((error,xx))
   e,xx=min(sol,key=lambda a:a[0]);v=(g-hand(actual)[:3,3])*4.;v*=min(1.,.45/max(np.linalg.norm(v),1e-10));step=J.T@np.linalg.solve(J@J.T+.06**2*np.eye(3),v*.02);limited=np.clip(actual+np.clip(step,-.06,.06),lo,hi);progress=hand(limited)[:3,3]-hand(actual)[:3,3]
   out['cases'].append({'goal':[x,y,z],'position_only_error_m':e,'position_solution_q':xx.tolist(),'minimum_limit_margin_position_solution_rad':float(np.minimum(xx-lo,hi-xx).min()),'actual_position_only_DLS_step_rad':step.tolist(),'joint_limit_clipped_one_step_palm_delta_m':progress.tolist()})
for row in out['cases']:
 if abs(row['goal'][1]-.39)>1e-5:continue
 g=np.array(row['goal'])
 def error(x):
  m=hand(x);return np.r_[m[:3,3]-g,.3*Rotation.from_matrix(target@m[:3,:3].T).as_rotvec()]
 sols=[]
 for seed in [actual,row['position_solution_q'],np.zeros(7)]:
  xx=least_squares(error,np.clip(seed,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=400).x;m=hand(xx);sols.append((np.linalg.norm(m[:3,3]-g),np.linalg.norm(Rotation.from_matrix(target@m[:3,:3].T).as_rotvec()),xx))
 e,a,xx=min(sols,key=lambda a:a[0]**2+.09*a[1]**2);row['original_fixed_quat_6D']={'position_error_m':float(e),'orientation_error_rad':float(a),'q_rad':xx.tolist()}
dest=Path(__file__).with_name('clearance_left_near150_nearest_y_audit.json');dest.write_text(json.dumps(out,indent=2)+'\n');print('shoulder',out['left_shoulder'],'q',out['actual_left_q'],'margin',out['limit_margins'])
for row in out['cases']:print(row['goal'],'poserr',round(row['position_only_error_m'],5),'stepmm',np.round(np.asarray(row['joint_limit_clipped_one_step_palm_delta_m'])*1000,2).tolist(),'6D',row.get('original_fixed_quat_6D',{}).get('position_error_m'))
