"""Offline six-dimensional endpoint feasibility; no runtime control edits."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from model70_arm_kinematics_audit import FK,REF,PARTS
from teacher_nominal70_reach_audit import TRACE
fk=FK();ref=json.loads(REF.read_text());names=ref['robot']['joint_names'];records=[json.loads(l) for l in TRACE.read_text().splitlines()];records=[d for d in records if 'joint_q'in d];out=[]
for t in [6,8,10]:
 d=min(records,key=lambda d:abs(d['elapsed_s']-t));q=dict(zip(names,d['joint_q']));case={'time_s':d['elapsed_s'],'cases':[]}
 for label,rx,gz in [('current_high',d['root13'][0],.8968959536),('rootX1_50_low',1.5,.7971959536)]:
  root=np.array(d['root13']);root[0]=rx;torso=fk.all(root,q)['torso_link'];row={'kind':label,'rootX':rx,'arms':{}}
  for side,y in [('left',.12),('right',.32)]:
   chain=[fk.byname[side+'_'+p+'_joint'] for p in PARTS];fixed=next(j for j in fk.joints if j['a']==side+'_wrist_yaw_link' and j['b']==side+'_hand_palm_link');lo=np.array([j['limits'][0] for j in chain]);hi=np.array([j['limits'][1] for j in chain]);target=Rotation.from_quat([0,2**-.5,(1 if side=='left' else -1)*2**-.5,0]).as_matrix();goal=np.array([1.35894255,y,gz]);actual=np.array([q[side+'_'+p+'_joint'] for p in PARTS])
   def hand(x):
    m=torso.copy()
    for j,a in zip(chain,x):
     r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(j['axis']*a).as_matrix();m=m@j['t0']@r@j['t1inv']
    return m@fixed['t0']@fixed['t1inv']
   def error(x):
    m=hand(x);return np.r_[m[:3,3]-goal,.3*Rotation.from_matrix(target@m[:3,:3].T).as_rotvec()]
   sol=[]
   for seed in [actual,np.zeros(7),[0,.1 if side=='left' else -.1,0,.2,0,0,0]]:
    x=least_squares(error,np.clip(seed,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=350,ftol=1e-10,gtol=1e-10,xtol=1e-10).x;m=hand(x);sol.append({'position_error_m':float(np.linalg.norm(m[:3,3]-goal)),'orientation_error_rad':float(np.linalg.norm(Rotation.from_matrix(target@m[:3,:3].T).as_rotvec())),'q_rad':x.tolist(),'min_limit_margin_rad':float(np.minimum(x-lo,hi-x).min())})
   row['arms'][side]=min(sol,key=lambda x:x['position_error_m']**2+.09*x['orientation_error_rad']**2)
  case['cases'].append(row)
 out.append(case)
p=Path(__file__).with_name('teacher_nominal70_6d_reach_audit.json');p.write_text(json.dumps(out,indent=2)+'\n')
for s in out:print(s['time_s'],[(c['kind'],{k:(round(a['position_error_m'],4),round(a['orientation_error_rad'],4)) for k,a in c['arms'].items()}) for c in s['cases']])
