"""Offline USD joint-frame FK/position IK; no Isaac application or control writes."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from pxr import Usd, UsdPhysics

ROOT=Path('/home/ly/saferobot')
ROBOT=ROOT/'scene_variants/seated_delivery_v4_continuous/runs/continuous41_larger_water_contact_fall_hd/capture/robot_sole_frozen.usdc'
TRACE=ROOT/'training/logs/paper_assets/safety_full1_trained70_cpu_video_20261116T120826Z/physical_trace.jsonl'
REF=ROOT/'training/safety_recovery/research/observable_reset_49s.json'
PARTS=('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')


def pose(p,q):
    q=np.asarray(q);m=np.eye(4);m[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();m[:3,3]=p;return m


def usdpose(p,q):return pose(p,[q.GetReal(),*q.GetImaginary()])


class FK:
    def __init__(self):
        stage=Usd.Stage.Open(str(ROBOT));self.joints=[]
        for p in stage.Traverse():
            if not p.IsA(UsdPhysics.Joint):continue
            j=UsdPhysics.Joint(p);a=j.GetBody0Rel().GetTargets();b=j.GetBody1Rel().GetTargets()
            if len(a)!=1 or len(b)!=1:continue
            rev=UsdPhysics.RevoluteJoint(p) if p.IsA(UsdPhysics.RevoluteJoint) else None
            self.joints.append(dict(name=p.GetName(),a=str(a[0]).split('/')[-1],b=str(b[0]).split('/')[-1],
                t0=usdpose(j.GetLocalPos0Attr().Get(),j.GetLocalRot0Attr().Get()),
                t1inv=np.linalg.inv(usdpose(j.GetLocalPos1Attr().Get(),j.GetLocalRot1Attr().Get())),
                axis=np.eye(3)['XYZ'.index(rev.GetAxisAttr().Get())] if rev else None,
                limits=np.deg2rad([rev.GetLowerLimitAttr().Get(),rev.GetUpperLimitAttr().Get()]) if rev else None))
        self.byname={j['name']:j for j in self.joints}

    def all(self,root,q):
        body={'pelvis':pose(root[:3],root[3:7])};todo=self.joints.copy()
        while todo:
            progressed=False
            for j in todo[:]:
                if j['a'] not in body:continue
                rot=np.eye(4)
                if j['axis'] is not None:rot[:3,:3]=Rotation.from_rotvec(j['axis']*q[j['name']]).as_matrix()
                body[j['b']]=body[j['a']]@j['t0']@rot@j['t1inv'];todo.remove(j);progressed=True
            if not progressed:break
        return body

    def arm_solver(self,root,q,side,goal,seed):
        # Fixed observed torso; only this arm's7 joints may change.
        torso=self.all(root,q)['torso_link'];chain=[self.byname[side+'_'+p+'_joint'] for p in PARTS]
        fixed=next(j for j in self.joints if j['a']==side+'_wrist_yaw_link' and j['b']==side+'_hand_palm_link')
        def hand(x):
            m=torso.copy()
            for j,angle in zip(chain,x):
                r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(j['axis']*angle).as_matrix();m=m@j['t0']@r@j['t1inv']
            return (m@fixed['t0']@fixed['t1inv'])[:3,3]
        lo=np.array([j['limits'][0] for j in chain]);hi=np.array([j['limits'][1] for j in chain]);seed=np.clip(seed,lo+1e-8,hi-1e-8)
        result=least_squares(lambda x:hand(x)-goal,seed,bounds=(lo,hi),max_nfev=180,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        return result.x,hand(result.x),float(np.linalg.norm(hand(result.x)-goal)),lo,hi


def main():
    reference=json.loads(REF.read_text());names=reference['robot']['joint_names'];records=[json.loads(l) for l in TRACE.read_text().splitlines()];records=[d for d in records if 'joint_q'in d]
    fk=FK();qref=dict(zip(names,reference['robot']['q']));body=fk.all(reference['robot']['root13'],qref)
    refs=reference['robot']['link_reference_root13'];errors={n:float(np.linalg.norm(body[n][:3,3]-v[:3])) for n,v in refs.items() if n in body}
    val=[]
    for d in records:
        b=fk.all(d['root13'],dict(zip(names,d['joint_q'])))
        val.append([float(np.linalg.norm(b[s+'_hand_palm_link'][:3,3]-d['palm_xyz'][i])) for i,s in enumerate(('left','right'))])
    out={'schema':'model70_offline_fk_position_ik_v1','trace':str(TRACE),'CPU_preview_not_GPU_matched':True,'FK_validation':{'source49_max_body_origin_error_m':max(errors.values()),'trace_max_palm_error_m_LR':np.max(val,axis=0).tolist()},'samples':[]}
    if max(errors.values())>1e-4 or np.max(val)>1e-4:
        raise RuntimeError('FK failed observed-state validation '+str(out['FK_validation']))
    rng=np.random.default_rng(191)
    for t in [.02,.5,1,1.5,2,2.5]:
        d=min(records,key=lambda x:abs(x['elapsed_s']-t));q=dict(zip(names,d['joint_q']));b=fk.all(d['root13'],q);sample={'elapsed_s':d['elapsed_s'],'root_xyz':d['root13'][:3],'support_N_LR':d['hand_support_N'],'arms':{}}
        for i,side in enumerate(('left','right')):
            armnames=[side+'_'+p+'_joint' for p in PARTS];actual=np.array([q[n] for n in armnames]);goal=np.array(d['support_prior_control']['arms'][i]['goal_world_m']);lowgoal=goal.copy();lowgoal[2]=.7971959536
            solved=[]
            for label,g in [('issued_goal',goal),('low_support_goal',lowgoal)]:
                candidates=[]
                for seed in [actual,np.array([0,.1 if side=='left' else -.1,0,.2,0,0,0]),*rng.uniform(-.5,.5,(3,7))]:
                    x,pos,error,lo,hi=fk.arm_solver(d['root13'],q,side,g,seed);candidates.append((error,x,pos))
                error,x,pos=min(candidates,key=lambda z:z[0]);solved.append({'goal_kind':label,'goal_m':g.tolist(),'best_position_error_m':error,'solution_q_rad':x.tolist(),'position_m':pos.tolist(),'distance_from_actual_q_l2_rad':float(np.linalg.norm(x-actual))})
            nearest=np.minimum(actual-lo,hi-actual)
            sample['arms'][side]={'actual_palm_m':d['palm_xyz'][i],'actual_q_rad':actual.tolist(),'nearest_joint_limit_margin_rad':nearest.tolist(),'joints_within_.03rad_limit':[n for n,m in zip(armnames,nearest) if m<.03],'position_only_multistart_IK':solved}
        out['samples'].append(sample)
    dest=Path(__file__).with_name('model70_offline_fk_ik_audit.json');dest.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['FK_validation']));print(dest)


if __name__=='__main__':main()
