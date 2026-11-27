"""FK/IK of the official 29-body-DOF G1 + 14 Dex3-1 finger joints.

Uses the actual selected USD joint frames and limits. Legacy joint targets are
seeds only: the extra wrist and waist DOFs are not filled by truncating a policy.
Coordinates are pelvis-relative metres; returned joint targets are radians.
"""
from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.append(str(PROJECT))
from g1_motion_kinematics import G1Kinematics, Joint, frame
from .joint_mapping import ARM_SUFFIXES, FINGER_SUFFIXES, ALL_43, joint_indices
from .grasp_frames import normalize_grasp_offsets

DEFAULT_STANDARD_ASSET = (PROJECT/'training/vendor/WBC-AGILE/downloads/isaac/'
                           'Robots/Unitree/G1/g1.usd')


class StandardG1Kinematics(G1Kinematics):
    def __init__(self, usd_path=DEFAULT_STANDARD_ASSET, robot_path=None,
                 physics_variant='PhysX', grasp_offsets=None):
        self.stage=Usd.Stage.Open(str(usd_path))
        if self.stage is None:
            raise RuntimeError(f'Cannot open official G1 USD: {usd_path}')
        root=self.stage.GetPrimAtPath(robot_path) if robot_path else self.stage.GetDefaultPrim()
        self.robot_path=str(root.GetPath())
        # Variant selections are session overrides, never edits to the asset.
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        variants=root.GetVariantSets()
        for name,value in [('left_hand','ThreeFinger'),('right_hand','ThreeFinger'),
                           ('Physics',physics_variant),('Sensor','None')]:
            if variants.HasVariantSet(name):
                variant=variants.GetVariantSet(name)
                if value not in variant.GetVariantNames():
                    raise ValueError(f'{name} has no {value}: {variant.GetVariantNames()}')
                variant.SetVariantSelection(value)
        bodies=[p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        pelvis=[p for p in bodies if p.GetName()=='pelvis']
        if len(pelvis)!=1:
            raise RuntimeError(f'Expected one pelvis, got {[str(p.GetPath()) for p in pelvis]}')
        self.pelvis_path=str(pelvis[0].GetPath())
        self.paths={p.GetName():str(p.GetPath()) for p in bodies}
        self.joints={};self.child_joints={}
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            schema=UsdPhysics.Joint(prim)
            parents,children=schema.GetBody0Rel().GetTargets(),schema.GetBody1Rel().GetTargets()
            if not parents or not children or str(children[0])==self.pelvis_path:
                continue
            parent,child=str(parents[0]),str(children[0])
            if not child.startswith(self.robot_path+'/'):
                continue
            axis,lower,upper=None,0.,0.
            if prim.IsA(UsdPhysics.RevoluteJoint):
                revolute=UsdPhysics.RevoluteJoint(prim)
                axis=revolute.GetAxisAttr().Get()
                lower,upper=np.radians([revolute.GetLowerLimitAttr().Get(),revolute.GetUpperLimitAttr().Get()])
            joint=Joint(prim.GetName(),parent,child,
                        frame(schema.GetLocalPos0Attr().Get(),schema.GetLocalRot0Attr().Get()),
                        np.linalg.inv(frame(schema.GetLocalPos1Attr().Get(),schema.GetLocalRot1Attr().Get())),
                        axis,float(lower),float(upper))
            self.joints[joint.name]=joint;self.child_joints[child]=joint
        self.movable_names=[name for name,joint in self.joints.items() if joint.axis]
        joint_indices(self.movable_names,ALL_43)
        self.zero=dict.fromkeys(self.movable_names,0.)
        # Explicit shared convention: selecting a calibrated seed must not
        # silently change the original geometry seed used by existing inputs.
        self.grasp_offsets=normalize_grasp_offsets(grasp_offsets)

    @staticmethod
    def arm_names(side):
        return [f'{side}_{part}_joint' for part in ARM_SUFFIXES]

    def grasp_offset(self,side):
        return np.asarray(self.grasp_offsets[side],dtype=float)

    def grasp_pose(self,side,q=None):
        transform=self.body_pose(f'{side}_hand_palm_link',q)
        transform[:3,3]+=transform[:3,:3]@self.grasp_offset(side)
        return transform

    def solve_arm(self,side,grasp_center_root,seed=None,desired_rotation=None,
                  keep_upright=True,include_waist=False,max_nfev=180):
        names=(['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
               if include_waist else [])+self.arm_names(side)
        return self._solve(names,lambda q:self.grasp_pose(side,q),grasp_center_root,
                           seed,desired_rotation,keep_upright,max_nfev=max_nfev)

    def finger_pose(self,side,closure):
        """Named seed, using real USD limits; not a claimed successful grasp."""
        fraction=float(np.clip(closure,0,1));sign=1. if side=='left' else -1.
        targets={'thumb_0':0.,'thumb_1':1.05,'thumb_2':.85,
                 'index_0':-.48,'index_1':-.90,'middle_0':-.48,'middle_1':-.90}
        result={}
        for part in FINGER_SUFFIXES:
            name=f'{side}_hand_{part}_joint';joint=self.joints[name]
            target=targets[part]*fraction*(sign if part!='thumb_0' else 1.)
            result[name]=float(np.clip(target,joint.lower+1e-6,joint.upper-1e-6))
        return result


if __name__=='__main__':
    import json
    kin=StandardG1Kinematics()
    report={'asset':str(DEFAULT_STANDARD_ASSET),'joint_count':len(kin.movable_names),
            'rest':kin.validate_rest_frames(),'arms':{}}
    for side,lateral in [('left',.16),('right',-.16)]:
        report['arms'][side]=kin.solve_arm(side,[.46,lateral,.16]).as_dict()
    print(json.dumps(report,indent=2))
