"""Single-env native evaluation presentation; no new physics views or sensors.

Construct after the existing SafetyRecoveryEnv is initialized. Call update()
once per rendered native state. Does not advance simulation or render itself.
"""
from pathlib import Path
import json
import sys
import numpy as np

SOURCE = Path('/home/ly/saferobot/scene_variants/seated_delivery_v4_continuous')
CAMERA_PATH = '/World/RightBottlePreviewCamera'


class EvaluationVisuals:
    def __init__(self, raw, *, camera_eye=(1.50, 1.95, 2.35),
                 camera_look=(1.80, -.05, .58), verify_each_frame=False):
        from pxr import Usd, UsdGeom, UsdSkel, UsdLux, Gf
        if raw.num_envs != 1:
            raise ValueError('Evaluation visuals require exactly one native environment')
        self.raw = raw
        self.verify_each_frame = verify_each_frame
        if str(SOURCE) not in sys.path:
            sys.path.insert(0, str(SOURCE))
        from visual_room import physics_signature, install_visual_room
        from visual_bottles import install_visual_bottles
        from visual_room_details_v2 import install_extra_details
        from restore_table_material import restore_table_material
        from visual_cabinet_water_v2 import install_visual_cabinet_water
        from visual_lighting_v3 import install_lighting
        from water_contact_v7 import WaterContactVisual
        self._physics_signature = physics_signature
        stage = raw.scene.stage
        before = physics_signature(stage)
        buffers = self.physical_snapshot()
        self.audit = {'schema': 'safety_eval_native_visuals_v1',
                      'no_new_physics_views_or_sensors': True,
                      'skin_motion_source': 'existing dynamics object_state_w, WXYZ; original ReactiveHuman skin math'}
        self.audit['bottles'] = install_visual_bottles(raw)
        self.audit['room'] = install_visual_room(raw)
        self.audit['extra_details'] = install_extra_details(raw)
        self.audit['table'] = restore_table_material(raw)
        water_audit = install_visual_cabinet_water(raw, puddle_center_xy=(1.90, -.06))
        self.water = WaterContactVisual(raw, water_audit)
        self.audit['water'] = self.water.status()
        if not stage.GetPrimAtPath('/World/light'):
            UsdLux.DomeLight.Define(stage, '/World/light').CreateIntensityAttr(1000.)
        self.audit['lighting'] = install_lighting(raw)
        self.origin = raw.scene.env_origins[0].detach().cpu().numpy().copy()
        meta = raw.human_metadata
        self.skin = json.loads((SOURCE/'ragdoll_skin_manifest.json').read_text())
        with np.load(SOURCE/'ragdoll_skin_data.npz') as data:
            self.parents = data['parent_indices'].copy()
            self.seated = data['seated_joint_matrices'].copy()
        self.names = self.skin['joint_names']
        self.owners = meta['bone_owners']
        self.skin_world = np.asarray(meta['skin_matrix_world'], dtype=float)
        self.inv_skin_world = np.linalg.inv(self.skin_world)
        self.rest_joint_world = self.skin_world[None] @ self.seated
        self.rest_body_inverse = {n: np.linalg.inv(np.asarray(b['rest_world_matrix']))
                                  for n, b in meta['bodies'].items()}
        self.body_indices = {n: raw.dynamic_names.index('human/'+n) for n in meta['bodies']}
        root = stage.GetPrimAtPath('/World/envs/env_0/Office/ReactiveHuman/Visual')
        if not root:
            raise RuntimeError('Evaluation scene must retain the original visual human skin')
        self.anim = next((UsdSkel.Animation(p) for p in Usd.PrimRange(root)
                          if p.IsA(UsdSkel.Animation)), None)
        if self.anim is None:
            raise RuntimeError('Original human UsdSkel.Animation missing')
        self.anim.GetJointsAttr().Set(self.skin['usd_joint_paths'])
        self.foot_specs = []
        for side in ('left', 'right'):
            self.foot_specs.append(next(s for s in raw.contact_channels.layout['sensors']
                                        if s.get('body_name') == side+'_ankle_roll_link'))
        camera = UsdGeom.Camera.Define(stage, CAMERA_PATH)
        camera.CreateFocalLengthAttr(30.)
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(20.25)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        eye = np.asarray(camera_eye)+self.origin
        look = np.asarray(camera_look)+self.origin
        UsdGeom.Xformable(camera.GetPrim()).MakeMatrixXform().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse())
        self.audit['camera'] = {'path': CAMERA_PATH, 'eye': eye.tolist(), 'look': look.tolist(),
                                'fixed_native_camera': True}
        if before != physics_signature(stage):
            raise RuntimeError('Evaluation visual installation changed physics signature')
        self.assert_physical_unchanged(buffers)
        self.audit['physics_signature_unchanged'] = True

    def physical_snapshot(self):
        """Read existing cached data only; no new tensor view is constructed."""
        raw = self.raw
        result = {'robot_root': raw.robot.data.root_state_w.clone(),
                  'robot_q': raw.robot.data.joint_pos.clone(),
                  'robot_qd': raw.robot.data.joint_vel.clone(),
                  'human': raw.dynamics.data.object_state_w.clone(),
                  'chair': raw.chair.data.root_state_w.clone(),
                  'chair_q': raw.chair.data.joint_pos.clone(),
                  'chair_qd': raw.chair.data.joint_vel.clone()}
        for side, bottle in raw.bottles.items():
            result['bottle_'+side] = bottle.data.root_state_w.clone()
        return result

    def assert_physical_unchanged(self, before):
        import torch
        after = self.physical_snapshot()
        if any(not torch.equal(value, after[key]) for key, value in before.items()):
            raise RuntimeError('Visual operation changed native physical buffers')

    def update(self, *, simulated_seconds=None):
        from pxr import Gf, Vt, UsdSkel
        from reactive_human import pose_matrix
        before = self.physical_snapshot() if self.verify_each_frame else None
        raw = self.raw
        states = raw.dynamics.data.object_state_w[0].detach().cpu().numpy()
        # Remove env translation to use the original skin/rest reference frame.
        current = {name: pose_matrix(states[i, :3]-self.origin, states[i, 3:7])
                   for name, i in self.body_indices.items()}
        delta = {n: matrix @ self.rest_body_inverse[n] for n, matrix in current.items()}
        joints_w = np.stack([delta[self.owners[n]] @ rest
                             for n, rest in zip(self.names, self.rest_joint_world)])
        joints_s = self.inv_skin_world[None] @ joints_w
        local = np.stack([joints_s[i] if p < 0 else np.linalg.inv(joints_s[p]) @ joints_s[i]
                          for i, p in enumerate(self.parents)])
        mats = Vt.Matrix4dArray([Gf.Matrix4d(x.T.tolist()) for x in local])
        translations, rotations, scales = UsdSkel.DecomposeTransforms(mats)
        self.anim.GetTranslationsAttr().Set(translations)
        self.anim.GetRotationsAttr().Set(rotations)
        self.anim.GetScalesAttr().Set(scales)
        forces = [raw.contact_channels.sensors[s['key']].data.net_forces_w[0, 0]
                  .detach().cpu().tolist() for s in self.foot_specs]
        time_s = (float(raw.sim.current_time) if simulated_seconds is None
                  else float(simulated_seconds))
        record = {'simulated_seconds': time_s,
                  'robot_body_state_world': raw.robot.data.body_state_w[0].detach().cpu().numpy(),
                  'foot_contact_force_world_N': [forces]}
        status = self.water.step(record)
        if before is not None:
            self.assert_physical_unchanged(before)
        return {'water': status, 'skin_body_count': len(self.body_indices),
                'simulated_seconds': time_s}


def install(raw, **kwargs):
    return EvaluationVisuals(raw, **kwargs)
