"""Read-only measured chair/human geometry and validated arm FK; no Kit."""
from pathlib import Path
import json
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
from model70_arm_kinematics_audit import FK,REF,TRACE,PARTS,pose

ROOT=Path('/home/ly/saferobot')
ROOM=ROOT/'training/safety_recovery/assets/room_training_collision.usdc'


def corners(lo,hi):
    return np.array([[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]])


def bounds_measured(cache,prim,owner,state):
    r=cache.ComputeRelativeBound(prim,owner).ComputeAlignedRange()
    v=corners(np.asarray(r.GetMin()),np.asarray(r.GetMax()))
    m=pose(state[:3],state[3:7]);w=v@m[:3,:3].T+m[:3,3]
    return w.min(0),w.max(0)


def main():
    reference=json.loads(REF.read_text());stage=Usd.Stage.Open(str(ROOM));cache=UsdGeom.BBoxCache(0,['default'],False,True);chair=stage.GetPrimAtPath('/Office/Room/Furniture/Chair1');fk=FK();names=reference['robot']['joint_names']
    records=[json.loads(l) for l in TRACE.read_text().splitlines()];records=[r for r in records if 'joint_q'in r]
    cases=[('source49',reference['robot']['root13'],reference['robot']['q'],reference['rigid_bodies']['chair/main'],{k.split('/')[1]:v for k,v in reference['rigid_bodies'].items() if k.startswith('human/')} )]
    human_names=sorted(k.split('/')[1] for k in reference['rigid_bodies'] if k.startswith('human/'))
    d=min(records,key=lambda r:abs(r['elapsed_s']-1.8));cases.append(('model70_cpu_t1_8',d['root13'],d['joint_q'],d['chair_root13'],dict(zip(human_names,d['human_root13']))))
    out={'schema':'chair_support_plan_b_geometry_v1','mass_main_kg':UsdPhysics.MassAPI(chair).GetMassAttr().Get(),'chair_is_free_articulation':'fivepassivecasters; do not treat asfixedanchor','cases':[],'method':'Source colliders transformed by measuredbodyposes; conservative humanworldAABBs from exactcollider localbounds; positionIK uses independently observedvalidatedFK.'}
    for label,root,qv,chair_state,humans in cases:
        q=dict(zip(names,qv));b=fk.all(root,q);shoulder=b['left_shoulder_pitch_link'][:3,3];human_bounds=[]
        for name,state in humans.items():
            owner=stage.GetPrimAtPath('/Office/ReactiveHuman/Bodies/'+name)
            if not owner:raise RuntimeError('Missinghumanbody '+name)
            for p in Usd.PrimRange(owner):
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    lo,hi=bounds_measured(cache,p,owner,state);human_bounds.append((name,lo,hi))
        result={'label':label,'left_shoulder_world_m':shoulder.tolist(),'pad_candidates':[]}
        for padname in ['ArmPad0','ArmPad1']:
            prim=stage.GetPrimAtPath(str(chair.GetPath())+'/'+padname+'/Collider');lo,hi=bounds_measured(cache,prim,chair,chair_state);z=hi[2]+.0203
            points=np.array([[x,y,z] for x in np.linspace(lo[0]+.01,hi[0]-.01,13) for y in np.linspace(lo[1]+.005,hi[1]-.005,5)])
            gaps=[]
            for point in points:
                distances=[(float(np.linalg.norm(np.maximum(np.maximum(a-point,point-c),0))),name) for name,a,c in human_bounds];gaps.append(min(distances))
            closest=points[np.argmin(np.linalg.norm(points-shoulder,axis=1))];actual=np.array([q['left_'+p+'_joint'] for p in PARTS]);sol=[]
            for seed in [actual,np.zeros(7),np.array([0,.1,0,.2,0,0,0])]:
                x,pos,error,_,_=fk.arm_solver(root,q,'left',closest,seed);sol.append((error,x))
            err,x=min(sol,key=lambda s:s[0]);k=int(np.argmax([x[0] for x in gaps]));minimum_to_rectangle=float(np.linalg.norm(np.maximum(np.maximum(np.array([lo[0],lo[1],z])-shoulder,shoulder-np.array([hi[0],hi[1],z])),0)))
            result['pad_candidates'].append({'name':padname,'measured_collider_world_aabb_m':[lo.tolist(),hi.tolist()],'palm_target_height_m':float(z),'shoulder_to_entire_pad_min_distance_m':minimum_to_rectangle,'left_chain_upperbound_m':.452091109,'nearest_sample_point_m':closest.tolist(),'constrained_position_IK_best_error_m':err,'best_position_IK_q_rad':x.tolist(),'largest_human_AABB_clearance_sample_m':points[k].tolist(),'largest_human_AABB_clearance_distance_m':gaps[k][0],'nearest_human_at_that_sample':gaps[k][1],'conservative_hand_clearance_after50mm_envelope_m':gaps[k][0]-.05})
        out['cases'].append(result)
    out['conclusion']='Do not recommend chair support unless a reachablecandidate also has verified human/bodypathclearance. Current samples remain armreach-limited; no physics locking or humanloadbearing permitted.'
    p=Path(__file__).with_name('chair_support_plan_b_geometry_audit.json');p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))


if __name__=='__main__':main()
