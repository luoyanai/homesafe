"""Endpoint6D check for offline waist alignment; no runtime writes."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from model70_arm_kinematics_audit import FK,TRACE,REF,PARTS
fk=FK();ref=json.loads(REF.read_text());names=ref['robot']['joint_names'];ds=[json.loads(l) for l in TRACE.read_text().splitlines()];d=min([x for x in ds if 'joint_q'in x],key=lambda d:abs(d['elapsed_s']-1.8));q=dict(zip(names,d['joint_q']));q['waist_yaw_joint']=-1.2;torso=fk.all(d['root13'],q)['torso_link'];seeds=json.loads(Path(__file__).with_name('model70_waist_refined_ik.json').read_text());case=next(c for c in seeds['cases'] if c['waist_yaw_rad']==-1.2);out={}
for side,y in [('left',.12),('right',.32)]:
 chain=[fk.byname[side+'_'+p+'_joint'] for p in PARTS];fixed=next(j for j in fk.joints if j['a']==side+'_wrist_yaw_link' and j['b']==side+'_hand_palm_link');lo=np.array([j['limits'][0] for j in chain]);hi=np.array([j['limits'][1] for j in chain]);target=Rotation.from_quat([0,2**-.5,(1 if side=='left' else -1)*2**-.5,0]).as_matrix();goal=np.array([1.38894255,y,.7971959536])
 def hand(x):
  m=torso.copy()
  for j,a in zip(chain,x):
   r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(j['axis']*a).as_matrix();m=m@j['t0']@r@j['t1inv']
  return m@fixed['t0']@fixed['t1inv']
 def error(x):
  m=hand(x);return np.r_[m[:3,3]-goal,.3*Rotation.from_matrix(target@m[:3,:3].T).as_rotvec()]
 sol=[]
 for seed in [case['arms'][side]['low_support']['q_rad'],[q[side+'_'+p+'_joint'] for p in PARTS],np.zeros(7),[0,.1 if side=='left' else -.1,0,.2,0,0,0]]:
  x=least_squares(error,np.clip(seed,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=500,ftol=1e-10,gtol=1e-10,xtol=1e-10).x;m=hand(x);sol.append({'position_error_m':float(np.linalg.norm(m[:3,3]-goal)),'orientation_error_rad':float(np.linalg.norm(Rotation.from_matrix(target@m[:3,:3].T).as_rotvec())),'q_rad':x.tolist(),'min_limit_margin_rad':float(np.minimum(x-lo,hi-x).min())})
 out[side]=min(sol,key=lambda x:x['position_error_m']**2+.09*x['orientation_error_rad']**2)
p=Path(__file__).with_name('model70_aligned_6d_ik_audit.json');p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
