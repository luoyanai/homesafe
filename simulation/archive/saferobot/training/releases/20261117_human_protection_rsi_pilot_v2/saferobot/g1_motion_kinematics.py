#!/usr/bin/env python3
"""USD-derived G1 FK/IK for manipulation and foot trajectories.

Coordinates are metres in the pelvis frame; joint targets are radians. The
grasp point is in front of the palm, between its three fingers. This module
plans joint positions; frictional grasp stability is checked by Isaac, not IK.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parent
DEFAULT_ASSET = ROOT / 'completed_scene/robots/g1_nologo.usdc'
ARM_SUFFIXES = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw',
                'elbow_pitch', 'elbow_roll')
LEG_SUFFIXES = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee',
                'ankle_pitch', 'ankle_roll')


def rotation_axis(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == 'X':
        return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    if axis == 'Y':
        return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    if axis == 'Z':
        return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    raise ValueError(axis)


def frame(position, quaternion):
    transform = np.eye(4)
    transform[:3, 3] = np.asarray(position, dtype=float)
    transform[:3, :3] = Rotation.from_quat(
        [*quaternion.GetImaginary(), quaternion.GetReal()]).as_matrix()
    return transform


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    frame0: np.ndarray
    inverse_frame1: np.ndarray
    axis: str | None = None
    lower: float = 0.
    upper: float = 0.


@dataclass
class IKResult:
    joints: dict[str, float]
    position_error_m: float
    orientation_error_degrees: float
    success: bool
    iterations: int

    def as_dict(self):
        return dict(joints=self.joints, position_error_m=self.position_error_m,
                    orientation_error_degrees=self.orientation_error_degrees,
                    success=self.success, iterations=self.iterations)


class G1Kinematics:
    """Kinematics read from joint frames, including the supplied conversion offsets."""

    def __init__(self, usd_path: str | Path = DEFAULT_ASSET,
                 robot_path: str | None = None):
        self.stage = Usd.Stage.Open(str(usd_path))
        if self.stage is None:
            raise RuntimeError(f'Could not open {usd_path}')
        root = self.stage.GetPrimAtPath(robot_path) if robot_path else self.stage.GetDefaultPrim()
        self.robot_path = str(root.GetPath())
        self.pelvis_path = self.robot_path + '/Geometry/pelvis'
        self.joints: dict[str, Joint] = {}
        self.child_joints: dict[str, Joint] = {}
        self.paths: dict[str, str] = {'pelvis': self.pelvis_path}
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            schema = UsdPhysics.Joint(prim)
            parents, children = schema.GetBody0Rel().GetTargets(), schema.GetBody1Rel().GetTargets()
            if not parents or not children or str(children[0]) == self.pelvis_path:
                continue
            parent, child = str(parents[0]), str(children[0])
            if not child.startswith(self.robot_path + '/'):
                continue
            axis, low, high = None, 0., 0.
            if prim.IsA(UsdPhysics.RevoluteJoint):
                revolute = UsdPhysics.RevoluteJoint(prim)
                axis = revolute.GetAxisAttr().Get()
                low, high = np.radians([revolute.GetLowerLimitAttr().Get(),
                                       revolute.GetUpperLimitAttr().Get()])
            joint = Joint(prim.GetName(), parent, child,
                          frame(schema.GetLocalPos0Attr().Get(), schema.GetLocalRot0Attr().Get()),
                          np.linalg.inv(frame(schema.GetLocalPos1Attr().Get(), schema.GetLocalRot1Attr().Get())),
                          axis, float(low), float(high))
            self.joints[joint.name] = joint
            self.child_joints[child] = joint
            self.paths[child.rsplit('/', 1)[1]] = child
        self.movable_names = [name for name, joint in self.joints.items() if joint.axis]
        self.zero = dict.fromkeys(self.movable_names, 0.)

    @staticmethod
    def arm_names(side):
        return [f'{side}_{suffix}_joint' for suffix in ARM_SUFFIXES]

    @staticmethod
    def leg_names(side):
        return [f'{side}_{suffix}_joint' for suffix in LEG_SUFFIXES]

    @staticmethod
    def grasp_offset(side):
        """Bottle centre in palm frame for a vertical 64 mm bottle.

        Local Z runs along the upper/lower finger separation and remains upright.
        Thumb is on -Y for the left hand and +Y for the right hand.
        """
        return np.array([.130, -.040 if side == 'left' else .040, 0.])

    def limits(self, names):
        return (np.array([self.joints[n].lower for n in names]),
                np.array([self.joints[n].upper for n in names]))

    def _world(self, path, q, memo):
        if path in memo:
            return memo[path]
        joint = self.child_joints[path]
        motion = np.eye(4)
        if joint.axis:
            motion[:3, :3] = rotation_axis(joint.axis, float(q.get(joint.name, 0.)))
        memo[path] = self._world(joint.parent, q, memo) @ joint.frame0 @ motion @ joint.inverse_frame1
        return memo[path]

    def body_pose(self, body_name, q=None):
        return self._world(self.paths.get(body_name, body_name), q or {},
                           {self.pelvis_path: np.eye(4)}).copy()

    def fk(self, q=None):
        """Return body-name -> pelvis-frame matrix for every joint-connected link."""
        memo = {self.pelvis_path: np.eye(4)}
        for path in self.child_joints:
            self._world(path, q or {}, memo)
        return {p.rsplit('/', 1)[-1]: m.copy() for p, m in memo.items()}

    def grasp_pose(self, side, q=None):
        palm = self.body_pose(f'{side}_palm_link', q)
        palm[:3, 3] += palm[:3, :3] @ self.grasp_offset(side)
        return palm

    def foot_pose(self, side, q=None):
        """Ankle-roll link origin, not the sole; preserve its initial sole offset."""
        return self.body_pose(f'{side}_ankle_roll_link', q)

    def _solve(self, names, pose_function, target_position, seed=None,
               target_rotation=None, keep_upright=False, tolerance_m=.006,
               max_nfev=180):
        q = dict(self.zero)
        if seed:
            q.update(seed)
        lower, upper = self.limits(names)
        start = np.clip([q[n] for n in names], lower + 1e-7, upper - 1e-7)
        target = np.asarray(target_position, dtype=float)
        rotation = None if target_rotation is None else np.asarray(target_rotation, dtype=float)

        def unpack(values):
            result = dict(q)
            result.update(zip(names, values))
            return result

        def residual(values):
            pose = pose_function(unpack(values))
            error = [pose[:3, 3] - target]
            if rotation is not None:
                error.append(Rotation.from_matrix(rotation.T @ pose[:3, :3]).as_rotvec() * .12)
            elif keep_upright:
                error.append((pose[:3, 2] - [0., 0., 1.]) * .12)
            # Resolve residual null-space near the previous solution without
            # materially trading away endpoint accuracy.
            error.append((values - start) * .00003)
            return np.concatenate(error)

        result = least_squares(residual, start, bounds=(lower + 1e-7, upper - 1e-7),
                               max_nfev=max_nfev, xtol=1e-9, ftol=1e-9, gtol=1e-9)
        solution = unpack(result.x)
        pose = pose_function(solution)
        position_error = float(np.linalg.norm(pose[:3, 3] - target))
        if rotation is not None:
            angle = np.linalg.norm(Rotation.from_matrix(rotation.T @ pose[:3, :3]).as_rotvec())
        elif keep_upright:
            angle = math.acos(float(np.clip(pose[2, 2], -1, 1)))
        else:
            angle = 0.
        return IKResult({name: float(solution[name]) for name in names}, position_error,
                        math.degrees(float(angle)), bool(position_error < tolerance_m and angle < .12),
                        int(result.nfev))

    def solve_arm(self, side, grasp_center_root, seed=None, desired_rotation=None,
                  keep_upright=True, include_waist=False, max_nfev=180):
        """Solve five arm joints for bottle centre; optional full orientation.

        Default constrains the bottle/grasp Z upright while allowing hand yaw,
        matching the available five arm DOFs. With include_waist=True the shared
        torso angle is returned too; when solving two hands, coordinate that
        shared torso target rather than applying two different torso results.
        """
        names = (['torso_joint'] if include_waist else []) + self.arm_names(side)
        return self._solve(names, lambda q: self.grasp_pose(side, q), grasp_center_root,
                           seed, desired_rotation, keep_upright, max_nfev=max_nfev)

    def solve_leg(self, side, ankle_position_root, seed=None, desired_rotation=None,
                  max_nfev=180):
        rotation = np.eye(3) if desired_rotation is None else desired_rotation
        return self._solve(self.leg_names(side), lambda q: self.foot_pose(side, q),
                           ankle_position_root, seed, rotation, max_nfev=max_nfev)

    def finger_pose(self, side, closure):
        """Conservative closure seed, to be limited by measured finger contacts.

        closure=0 is the supplied open hand. The three opposing finger chains
        close with mirrored joint signs; these are not a grasp-success signal.
        """
        fraction = float(np.clip(closure, 0., 1.))
        sign = 1. if side == 'left' else -1.
        angles = {'zero': 0., 'one': 1.05, 'two': .85, 'three': -.48,
                  'four': -.90, 'five': -.48, 'six': -.90}
        result = {}
        for name, value in angles.items():
            joint_name = f'{side}_{name}_joint'
            joint = self.joints[joint_name]
            angle = value * fraction * (sign if name != 'zero' else 1.)
            result[joint_name] = float(np.clip(angle, joint.lower + 1e-6, joint.upper - 1e-6))
        return result

    def validate_rest_frames(self):
        cache = UsdGeom.XformCache()
        pelvis = np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.pelvis_path))).T
        inverse_pelvis = np.linalg.inv(pelvis)
        errors = {}
        for name, pose in self.fk().items():
            expected = inverse_pelvis @ np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.paths[name]))).T
            errors[name] = float(np.max(np.abs(pose - expected)))
        return {'maximum_matrix_error': max(errors.values()), 'body_errors': errors}


if __name__ == '__main__':
    kin = G1Kinematics()
    report = {'rest': kin.validate_rest_frames(), 'arms': {}, 'legs': {}}
    for side, lateral in [('left', .16), ('right', -.16)]:
        target = [.46, lateral, .128]
        result = kin.solve_arm(side, target)
        report['arms'][side] = result.as_dict()
        rest = kin.foot_pose(side)
        target_foot = rest[:3, 3] + [.06, 0., .035]
        report['legs'][side] = kin.solve_leg(side, target_foot).as_dict()
    print(json.dumps(report, indent=2))
