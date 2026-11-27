"""Offline late-stable stance reach audit; no simulator or body writes."""
import json
from pathlib import Path
import numpy as np
from model70_arm_kinematics_audit import FK,REF,PARTS

TRACE=Path('/home/ly/saferobot/training/logs/safety_recovery/support_recovery_targeted_20261116/teacher_nominal70_cpu1/physical_trace.jsonl')


def main():
    records=[json.loads(l) for l in TRACE.read_text().splitlines()];records=[d for d in records if 'joint_q'in d];reference=json.loads(REF.read_text());names=reference['robot']['joint_names'];fk=FK();out={'schema':'teacher_nominal70_late_stance_position_reach_v1','source_trace':str(TRACE),'counterfactual':'rootX translation only in offlineFK, rootyaw/height/legs/waist unchanged; must be achieved by realwalking, no rolloutstatewrites','samples':[]}
    for t in [6,8,10]:
        d=min(records,key=lambda d:abs(d['elapsed_s']-t));q=dict(zip(names,d['joint_q']));body=fk.all(d['root13'],q);r=d['root13'];w,x,y,z=r[3:7];sample={'elapsed_s':d['elapsed_s'],'root_xyz':r[:3],'root_yaw_rad':float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))),'arms':{},'rootX_cases':[]}
        for i,side in enumerate(('left','right')):
            armnames=[side+'_'+p+'_joint' for p in PARTS];actual=np.array([q[n] for n in armnames]);lo=np.array([fk.byname[n]['limits'][0] for n in armnames]);hi=np.array([fk.byname[n]['limits'][1] for n in armnames]);margin=np.minimum(actual-lo,hi-actual)
            sample['arms'][side]={'shoulder_world_m':body[side+'_shoulder_pitch_link'][:3,3].tolist(),'palm_world_m':d['palm_xyz'][i],'observed_palm_FK_error_m':float(np.linalg.norm(body[side+'_hand_palm_link'][:3,3]-d['palm_xyz'][i])),'actual_q_rad':actual.tolist(),'limit_margin_rad':margin.tolist(),'joints_within_.03rad_limit':[n for n,m in zip(armnames,margin) if m<.03],'target_minus_q_rad':(np.array(d['targets'])[ [names.index(n) for n in armnames]]-actual).tolist(),'contact_N':d['hand_support_N'][i],'actual_issued_goal':d['support_prior_control']['arms'][i]}
        for rx in [r[0],1.58,1.54,1.50]:
            root=np.array(r);root[0]=rx;case={'rootX_m':float(rx),'arms':{}}
            for i,(side,y) in enumerate([('left',.12),('right',.32)]):
                actual=np.array([q[side+'_'+p+'_joint'] for p in PARTS]);arm={}
                for label,goalz in [('high_clearance',.8968959536),('low_support',.7971959536)]:
                    goal=np.array([1.35894255,y,goalz]);candidates=[]
                    for seed in [actual,np.zeros(7),np.array([0,.1 if side=='left' else -.1,0,.2,0,0,0])]:
                        xx,pos,error,lo,hi=fk.arm_solver(root,q,side,goal,seed);candidates.append((error,xx))
                    good=[c for c in candidates if c[0]<.001];error,xx=min(good,key=lambda c:np.linalg.norm(c[1]-actual)) if good else min(candidates,key=lambda c:c[0]);arm[label]={'position_error_m':error,'solution_q_rad':xx.tolist(),'min_limit_margin_rad':float(np.minimum(xx-lo,hi-xx).min()),'max_joint_motion_rad':float(np.max(abs(xx-actual)))}
                case['arms'][side]=arm
            sample['rootX_cases'].append(case)
        out['samples'].append(sample)
    dest=Path(__file__).with_name('teacher_nominal70_reach_audit.json');dest.write_text(json.dumps(out,indent=2)+'\n')
    for s in out['samples']:
        print('t',s['elapsed_s'],'root',s['root_xyz'],'yaw',s['root_yaw_rad'],'leftshoulder',s['arms']['left']['shoulder_world_m'],'leftlimits',s['arms']['left']['joints_within_.03rad_limit'])
        for c in s['rootX_cases']:print('rootX',c['rootX_m'],{side:[round(v['position_error_m'],5) for v in a.values()] for side,a in c['arms'].items()})


if __name__=='__main__':main()
