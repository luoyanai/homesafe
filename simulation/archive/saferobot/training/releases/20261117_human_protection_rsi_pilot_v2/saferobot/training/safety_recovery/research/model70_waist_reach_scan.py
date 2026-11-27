"""Read-only counterfactual joint-space IK scan; no physical rollout claim."""
import json
from pathlib import Path
import numpy as np
from model70_arm_kinematics_audit import FK,TRACE,REF,PARTS


def main():
    records=[json.loads(l) for l in TRACE.read_text().splitlines()];records=[d for d in records if 'joint_q'in d]
    reference=json.loads(REF.read_text());names=reference['robot']['joint_names'];fk=FK();out={'schema':'model70_waist_reach_scan_v1','FK_validation_reference':'model70_offline_fk_ik_audit.json','scope':'Only waist_yaw and armjoint candidate values changed in offline FK. Root,legs,waistrollpitch fixed observed. No physics simulation, collision guarantee or instantaneous jointwrite proposed.','scans':[]}
    for t in [.02,1.,1.8]:
        d=min(records,key=lambda x:abs(x['elapsed_s']-t));q0=dict(zip(names,d['joint_q']));row={'elapsed_s':d['elapsed_s'],'root_xyz':d['root13'][:3],'observed_waist_yaw':q0['waist_yaw_joint'],'cases':[]}
        for waist in [q0['waist_yaw_joint'],-.2,-.4,-.6,-.8,-1.,-1.1,-1.2,.4,.8,1.1]:
            q=q0.copy();q['waist_yaw_joint']=waist;b=fk.all(d['root13'],q);torsoyaw=float(np.arctan2(b['torso_link'][1,0],b['torso_link'][0,0]));case={'waist_yaw_rad':waist,'torso_yaw_rad':torsoyaw,'goals':[]}
            for edge_inset in [.055,.025]:
                gcase={'edge_inset_m':edge_inset,'arms':{}}
                for side,y in [('left',.12),('right',.32)]:
                    actual=np.array([q[side+'_'+p+'_joint'] for p in PARTS]);goal=np.array([1.41394255-edge_inset,y,.7971959536]);candidates=[]
                    for seed in [actual,np.array([0,.1 if side=='left' else -.1,0,.2,0,0,0]),np.zeros(7)]:
                        x,pos,error,lo,hi=fk.arm_solver(d['root13'],q,side,goal,seed);candidates.append((error,x,pos))
                    good=[c for c in candidates if c[0]<.001];error,x,pos=min(good,key=lambda c:np.linalg.norm(c[1]-actual)) if good else min(candidates,key=lambda c:c[0])
                    gcase['arms'][side]={'error_m':error,'q_rad':x.tolist(),'max_joint_motion_rad':float(np.max(np.abs(x-actual))),'shoulder_world_m':b[side+'_shoulder_pitch_link'][:3,3].tolist()}
                case['goals'].append(gcase)
            row['cases'].append(case)
        out['scans'].append(row)
    dest=Path(__file__).with_name('model70_waist_reach_scan_audit.json');dest.write_text(json.dumps(out,indent=2)+'\n')
    for s in out['scans']:
        print('time',s['elapsed_s'])
        for c in s['cases']:
            print(round(c['waist_yaw_rad'],3),round(c['torso_yaw_rad'],3),[[round(g['arms'][side]['error_m'],4) for side in ('left','right')] for g in c['goals']])


if __name__=='__main__':main()
