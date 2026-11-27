"""Static gravity load from native masses/COMs plus validatedFK, not measuredtorque."""
import json
from pathlib import Path
import numpy as np
from model70_arm_kinematics_audit import FK,REF,PARTS
from teacher_nominal70_reach_audit import TRACE

p=TRACE.parent;report=json.loads((p/'support_arm_diagnostic_report.json').read_text());props=report['initial_native_physical_properties']['robot'];names=props['joint_names'];body_names=props['body_names'];mass=np.asarray(props['get_masses']['value'])[0];com=np.asarray(props['get_coms']['value'])[0,:,:3];K=np.asarray(props['get_dof_stiffnesses']['value'])[0];D=np.asarray(props['get_dof_dampings']['value'])[0];records=[json.loads(l) for l in TRACE.read_text().splitlines()];records=[d for d in records if 'joint_q'in d];fk=FK();armnames=['left_'+x+'_joint' for x in PARTS];ids=[names.index(n) for n in armnames];leftbodies=[(i,n) for i,n in enumerate(body_names) if n.startswith('left_shoulder') or n.startswith('left_elbow') or n.startswith('left_wrist') or n.startswith('left_hand')]

def potential(root,q):
    b=fk.all(root,q);return sum(mass[i]*9.81*(b[n][:3,:3]@com[i]+b[n][:3,3])[2] for i,n in leftbodies)

out={'schema':'static_gravity_generalized_arm_load_v1','method':'Differentiate gravitationalpotential of allleftarm descendant native measured masses/COMs through validatedUSD FK; K(error)-Dqdot is instantaneous continuousPD estimate only, not PhysX implicitdrive measuredtorque.','leftarm_total_mass_kg':float(sum(mass[i] for i,n in leftbodies)),'samples':[]}
for t in [6,8,10]:
 d=min(records,key=lambda d:abs(d['elapsed_s']-t));q=dict(zip(names,d['joint_q']));g=[];h=1e-5
 for n in armnames:
  qp=q.copy();qm=q.copy();qp[n]+=h;qm[n]-=h;g.append((potential(d['root13'],qp)-potential(d['root13'],qm))/(2*h))
 error=np.asarray(d['targets'])[ids]-np.asarray(d['joint_q'])[ids];pd=K[ids]*error-D[ids]*np.asarray(d['joint_qd'])[ids];out['samples'].append({'time_s':d['elapsed_s'],'required_static_gravity_compensation_Nm':g,'instantaneous_Kerror_minus_Dqd_estimate_Nm':pd.tolist(),'difference_estimate_minus_gravity_Nm':(pd-g).tolist()})
p=Path(__file__).with_name('teacher_nominal70_static_arm_load_audit.json');p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
