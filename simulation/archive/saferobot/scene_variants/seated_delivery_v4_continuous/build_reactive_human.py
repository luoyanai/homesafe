#!/usr/bin/env python3
"""Build a free, finite-mass seated human proxy without launching simulation.

The original rig supplies the initial pose only. Subsequent body motion must
come from gravity, contacts, D6 constraints and bounded relative joint drives.
Masses, proxy sizes and muscle parameters are engineering approximations, not
biomechanically calibrated human parameters. Angles in USD are degrees.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
ROOT = '/Office/ReactiveHuman'
CHAIR = '/Office/Room/Furniture/Chair1'
OLD_PERSON = '/Office/Room/People/SeatedAdult'
UNITS_SOURCE = 'https://openusd.org/release/api/class_usd_physics_drive_a_p_i.html'
D6_SOURCE = 'https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/joints.html'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rigid(matrix):
    value = np.array(matrix, dtype=np.float64, copy=True)
    u, _, vt = np.linalg.svd(value[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0.:
        u[:, -1] *= -1.; r = u @ vt
    value[:3, :3] = r
    return value


def gf_matrix(column_matrix):
    return Gf.Matrix4d(*np.asarray(column_matrix).T.reshape(-1).tolist())


def quaternion(rotation):
    transform = np.eye(4); transform[:3, :3] = rotation
    q = gf_matrix(transform).ExtractRotationQuat()
    return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*q.GetImaginary()))


def vector(value):
    return Gf.Vec3f(*np.asarray(value, dtype=float).tolist())


def align_z(direction):
    z = np.asarray(direction, dtype=float); z /= np.linalg.norm(z)
    helper = np.array([1., 0., 0.]) if abs(z[0]) < .9 else np.array([0., 1., 0.])
    x = np.cross(helper, z); x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def contact_report(prim):
    # Author actual schema names without importing/starting omni/Kit.
    prim.AddAppliedSchema('PhysxContactReportAPI')
    prim.CreateAttribute('physxContactReport:threshold', Sdf.ValueTypeNames.Float).Set(0.)


def dynamic_body(prim, mass):
    api = UsdPhysics.RigidBodyAPI.Apply(prim)
    api.CreateRigidBodyEnabledAttr(True); api.CreateKinematicEnabledAttr(False)
    api.CreateStartsAsleepAttr(False)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    prim.AddAppliedSchema('PhysxRigidBodyAPI')
    prim.CreateAttribute('physxRigidBody:disableGravity', Sdf.ValueTypeNames.Bool).Set(False)
    prim.CreateAttribute('physxRigidBody:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(12)
    prim.CreateAttribute('physxRigidBody:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(4)
    contact_report(prim)


def definitions(names, seated):
    pos = lambda name: seated[names.index(name), :3, 3].copy()
    # name, primary bone, parent body, mass fraction, shape and character-local geometry.
    result = [
        ('pelvis', 'Hip', None, .14, 'box', ([0., -.005, .606], [.24, .18, .13])),
        ('abdomen', 'Spine01', 'pelvis', .10, 'box', ([0., -.015, .744], [.22, .15, .17])),
        ('chest', 'Spine02', 'abdomen', .27, 'box', ([0., .015, .946], [.27, .17, .24])),
        ('head', 'Head', 'chest', .07, 'capsule', (np.array([0., .014, 1.14]), np.array([0., .014, 1.247]), .069)),
    ]
    for side in ('L', 'R'):
        result += [
            (side+'_upperarm', side+'_Upperarm', 'chest', .028, 'capsule', (pos(side+'_Upperarm'), pos(side+'_Forearm'), .043)),
            (side+'_forearm', side+'_Forearm', side+'_upperarm', .016, 'capsule', (pos(side+'_Forearm'), pos(side+'_Hand'), .034)),
            (side+'_hand', side+'_Hand', side+'_forearm', .006, 'capsule', (pos(side+'_Hand'), pos(side+'_Mid1'), .029)),
            (side+'_thigh', side+'_Thigh', 'pelvis', .10, 'capsule', (pos(side+'_Thigh'), pos(side+'_Calf'), .055)),
            (side+'_calf', side+'_Calf', side+'_thigh', .045, 'capsule', (pos(side+'_Calf'), pos(side+'_Foot'), .043)),
            (side+'_foot', side+'_Foot', side+'_calf', .015, 'box', (pos(side+'_Foot')+np.array([0., -.065, -.04]), [.09, .22, .065])),
        ]
    assert len(result) == 16 and abs(sum(x[3] for x in result)-1.) < 1.e-9
    return result


def joint_parameters(name):
    # Limits are degrees relative to the authored seated pose, in initial
    # character X/Y/Z axes. These are approximate restraint ranges, not ROM data.
    if name == 'abdomen': return [(-25., 25.), (-20., 20.), (-20., 20.)], (80., 8., 35.)
    if name == 'chest': return [(-25., 25.), (-20., 20.), (-20., 20.)], (65., 7., 30.)
    if name == 'head': return [(-45., 45.)]*3, (20., 2., 6.)
    if name.endswith('upperarm'): return [(-65., 65.), (-75., 75.), (-55., 55.)], (12., 1.5, 10.)
    if name.endswith('forearm'): return [(-80., 45.), (-15., 15.), (-15., 15.)], (8., 1., 6.)
    if name.endswith('hand'): return [(-25., 25.)]*3, (4., .5, 3.)
    if name.endswith('thigh'): return [(-45., 45.), (-25., 25.), (-20., 20.)], (35., 4., 30.)
    if name.endswith('calf'): return [(-85., 30.), (-5., 5.), (-5., 5.)], (25., 3., 22.)
    if name.endswith('foot'): return [(-30., 30.), (-15., 15.), (-15., 15.)], (15., 2., 10.)
    raise ValueError(name)


def collider(stage, body, body_world, skin_world, shape, geometry, mass):
    local_from_world = np.linalg.inv(body_world)
    if shape == 'box':
        center, size = (np.asarray(x, dtype=float) for x in geometry)
        shape_character = np.eye(4); shape_character[:3, 3] = center
        prim = UsdGeom.Cube.Define(stage, str(body.GetPath())+'/Collider')
        prim.CreateSizeAttr(1.)
        # Scale belongs to the collision geometry, never the rigid body frame.
        shape_world = skin_world @ shape_character
        shape_local = local_from_world @ shape_world
        prim.AddTransformOp().Set(gf_matrix(shape_local @ np.diag([*size, 1.])))
        inertia = mass/12.*np.array([size[1]**2+size[2]**2, size[0]**2+size[2]**2, size[0]**2+size[1]**2])
        proxy = {'shape': shape, 'center_character_m': center.tolist(), 'size_m': size.tolist()}
        # Eight points permit exact initial box/AABB checks without a simulator.
        samples = np.array([center+size/2.*np.array([x, y, z]) for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
        radius = 0.
    else:
        a, b, radius = geometry; a, b = np.array(a), np.array(b)
        length = np.linalg.norm(b-a); rotation = align_z(b-a)
        center = (a+b)/2.; shape_character = np.eye(4)
        shape_character[:3, :3] = rotation; shape_character[:3, 3] = center
        shape_world = skin_world @ shape_character; shape_local = local_from_world @ shape_world
        prim = UsdGeom.Capsule.Define(stage, str(body.GetPath())+'/Collider')
        prim.CreateAxisAttr('Z'); prim.CreateRadiusAttr(float(radius))
        # Limb capsule tips end at the actual segment endpoints. Head uses its
        # specified cylinder-center endpoints, reaching the actual mesh crown.
        cylinder_length = length if body.GetName() == 'head' else max(.005, length-2.*radius)
        prim.CreateHeightAttr(float(cylinder_length)); prim.AddTransformOp().Set(gf_matrix(shape_local))
        total_length = cylinder_length+2.*radius
        inertia = mass*np.array([(3.*radius**2+total_length**2)/12.]*2+[radius**2/2.])
        proxy = {'shape': shape, 'segment_start_character_m': a.tolist(), 'segment_end_character_m': b.tolist(),
                 'radius_m': radius, 'cylinder_height_m': float(cylinder_length)}
        half = rotation[:, 2]*cylinder_length/2.
        samples = np.linspace(center-half, center+half, 81)
    UsdPhysics.CollisionAPI.Apply(prim.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdGeom.Imageable(prim).MakeInvisible()
    prim.GetPrim().CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(.002)
    prim.GetPrim().CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.)
    mass_api = UsdPhysics.MassAPI(body)
    mass_api.CreateCenterOfMassAttr(vector(shape_local[:3, 3]))
    mass_api.CreateDiagonalInertiaAttr(vector(inertia))
    mass_api.CreatePrincipalAxesAttr(quaternion(shape_local[:3, :3]))
    assert np.isfinite(inertia).all() and (inertia > 0.).all()
    world_samples = (skin_world @ np.column_stack((samples, np.ones(len(samples)))).T).T[:, :3]
    proxy.update(path=str(prim.GetPath()), center_of_mass_body_local_m=shape_local[:3, 3].tolist(),
                 diagonal_inertia_kg_m2=inertia.tolist())
    return proxy, world_samples, radius


def build(output, data_path, manifest_path, base_room, total_mass_kg=65., initial_vertical_clearance=.08, dynamic_chair=True):
    output = Path(output).resolve(); base_room = Path(base_room).resolve(strict=True)
    data_path, manifest_path = Path(data_path).resolve(strict=True), Path(manifest_path).resolve(strict=True)
    if output.exists(): raise FileExistsError(output)
    if not 30. <= total_mass_kg <= 120. or not 0. <= initial_vertical_clearance <= .15:
        raise ValueError('Explicit bounded approximate adult mass and initial scene clearance required')
    data = np.load(data_path); source = json.loads(manifest_path.read_text()); names = source['joint_names']
    seated = data['seated_joint_matrices']; assert seated.shape == (len(names), 4, 4) and np.isfinite(seated).all()
    skin_world = rigid(source['root_placement']['canonical_character_local_to_world_column'])
    skin_world[2, 3] += initial_vertical_clearance
    stage = Usd.Stage.CreateNew(str(output)); stage.GetRootLayer().subLayerPaths = [str(base_room)]
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/Office'))
    if not stage.GetPrimAtPath(OLD_PERSON): raise ValueError('Expected original static person branch')
    stage.OverridePrim(OLD_PERSON).SetActive(False)
    UsdGeom.Xform.Define(stage, ROOT)
    UsdGeom.Scope.Define(stage, ROOT+'/Bodies'); UsdGeom.Scope.Define(stage, ROOT+'/Joints')
    UsdGeom.Xform.Define(stage, ROOT+'/Visual')
    chair = stage.GetPrimAtPath(CHAIR)
    if not chair: raise ValueError('Expected original Chair1')
    chair_colliders = [p for p in Usd.PrimRange(chair) if p.HasAPI(UsdPhysics.CollisionAPI)]
    if any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in Usd.PrimRange(chair) if p != chair):
        raise ValueError('Dynamic chair must be one compound rigid body, no nested body replacement')
    if dynamic_chair: dynamic_body(stage.OverridePrim(CHAIR), 12.)
    cache = UsdGeom.XformCache()
    chair_world = np.array(cache.GetLocalToWorldTransform(chair)).T
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render])
    chair_bounds = {}
    for p in chair_colliders:
        extent = bbox.ComputeWorldBound(p).ComputeAlignedRange()
        chair_bounds[str(p.GetPath())] = [list(extent.GetMin()), list(extent.GetMax())]
    bodies, joints, overlap_checks = {}, {}, []
    for name, bone, parent, fraction, shape, geometry in definitions(names, seated):
        body_local = rigid(seated[names.index(bone)]); world = skin_world @ body_local
        prim = UsdGeom.Xform.Define(stage, ROOT+'/Bodies/'+name)
        prim.AddTransformOp().Set(gf_matrix(world)); dynamic_body(prim.GetPrim(), total_mass_kg*fraction)
        proxy, samples, radius = collider(stage, prim.GetPrim(), world, skin_world, shape, geometry, total_mass_kg*fraction)
        bodies[name] = {'path': str(prim.GetPath()), 'joint_name': bone, 'bone_index': names.index(bone),
                        'parent_body': parent, 'rest_world_matrix': world.tolist(), 'rest_local_matrix': body_local.tolist(),
                        'mass_kg': total_mass_kg*fraction, 'collider': proxy, 'contact_report_enabled': True}
        # Conservative initial overlap audit uses actual chair collider world
        # AABBs. It is not a contact/settling simulation or a chair-mesh SDF.
        for path, bounds in chair_bounds.items():
            lo, hi = map(np.asarray, bounds)
            closest = np.maximum(np.maximum(lo-samples, samples-hi), 0.)
            distance = np.linalg.norm(closest, axis=1)
            if shape == 'capsule': penetration = float(max(0., radius-float(distance.min())))
            else:
                inside = ((samples > lo) & (samples < hi)).all(1)
                penetration = float(np.minimum(samples[inside]-lo, hi-samples[inside]).min()) if inside.any() else 0.
            if penetration > .001:
                overlap_checks.append({'body': name, 'chair_collider': path, 'conservative_penetration_m': penetration})
    for name, body in bodies.items():
        parent = body['parent_body']
        if parent is None: continue
        world = np.array(body['rest_world_matrix']); parent_world = np.array(bodies[parent]['rest_world_matrix'])
        anchor = world[:3, 3].copy()
        if name == 'head': anchor = (skin_world @ seated[names.index('NeckTwist01')])[:3, 3]
        frame = skin_world[:3, :3]
        local0, local1 = np.linalg.inv(parent_world) @ np.r_[anchor, 1.], np.linalg.inv(world) @ np.r_[anchor, 1.]
        rot0, rot1 = parent_world[:3, :3].T @ frame, world[:3, :3].T @ frame
        joint = UsdPhysics.Joint.Define(stage, ROOT+'/Joints/'+parent+'__'+name)
        joint.CreateBody0Rel().SetTargets([bodies[parent]['path']]); joint.CreateBody1Rel().SetTargets([body['path']])
        joint.CreateLocalPos0Attr(vector(local0[:3])); joint.CreateLocalPos1Attr(vector(local1[:3]))
        joint.CreateLocalRot0Attr(quaternion(rot0)); joint.CreateLocalRot1Attr(quaternion(rot1))
        joint.CreateCollisionEnabledAttr(False)
        joint.CreateExcludeFromArticulationAttr(True)
        for axis in ('transX', 'transY', 'transZ'):
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            limit.CreateLowAttr(1.); limit.CreateHighAttr(-1.)  # low>high means locked in USD
        limits, (kp, kd, cap) = joint_parameters(name)
        drives = {}
        for axis, bounds in zip(('rotX', 'rotY', 'rotZ'), limits):
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            limit.CreateLowAttr(bounds[0]); limit.CreateHighAttr(bounds[1])
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), axis)
            drive.CreateTypeAttr('force'); drive.CreateTargetPositionAttr(0.); drive.CreateTargetVelocityAttr(0.)
            drive.CreateStiffnessAttr(kp*math.pi/180.); drive.CreateDampingAttr(kd*math.pi/180.)
            drive.CreateMaxForceAttr(cap)
            drives[axis] = {'limits_deg': bounds, 'target_deg': 0., 'kp_Nm_per_rad': kp, 'kd_Nms_per_rad': kd,
                            'USD_kp_Nm_per_deg': kp*math.pi/180., 'USD_kd_Nms_per_deg': kd*math.pi/180., 'max_torque_per_axis_Nm': cap}
        # Both native connected-joint collision disable and explicit symmetric
        # adjacent-body filters. Other human self-contact remains physical.
        for a, b in ((parent, name), (name, parent)):
            api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(bodies[a]['path']))
            api.CreateFilteredPairsRel().AddTarget(bodies[b]['path'])
        joints[name] = {'path': str(joint.GetPath()), 'parent_body': parent, 'child_body': name,
                        'anchor_world': anchor.tolist(), 'local_pos0': local0[:3].tolist(), 'local_pos1': local1[:3].tolist(),
                        'local_rot0_wxyz': [float(quaternion(rot0).GetReal()), *map(float, quaternion(rot0).GetImaginary())],
                        'local_rot1_wxyz': [float(quaternion(rot1).GetReal()), *map(float, quaternion(rot1).GetImaginary())],
                        'translation_locked': True, 'drives': drives, 'world_connection': False, 'adjacent_collision_filtered': True}
    stage.GetRootLayer().Save()
    metadata = {'schema': 'seated_free_rigid_human_v1', 'output': str(output), 'output_sha256': digest(output),
                'base_room': str(base_room), 'base_room_sha256': digest(base_room), 'source_NPZ': str(data_path), 'source_NPZ_sha256': digest(data_path),
                'source_manifest': str(manifest_path), 'source_manifest_sha256': digest(manifest_path),
                'matrix_convention': 'column vectors, meters, room canonical Z-up world; Gf USD matrices are transposed on write',
                'root_path': ROOT, 'bodies': bodies, 'joints': joints, 'body_count': len(bodies), 'joint_count': len(joints),
                'skin_matrix_world': skin_world.tolist(), 'initial_vertical_clearance_m': initial_vertical_clearance,
                'initial_clearance_scope': 'Whole human rigid pose/anchors/skin initialspawn shifted together; native gravity must settle it. No running pose correction.',
                'visual_mount_path': ROOT+'/Visual', 'visual_source_rig': str(HERE/'seated_person_rig.usdc'),
                'old_static_person_branch_inactive': OLD_PERSON, 'total_human_mass_kg': total_mass_kg,
                'all_bodies_free_dynamic': True, 'pelvis_world_joint': False, 'kinematic_bodies': [],
                'joint_solver': 'Standalone maximal-coordinate D6; all joints excluded from articulations; no world joint',
                'chair': {'path': CHAIR, 'dynamic': dynamic_chair, 'mass_kg': 12. if dynamic_chair else None,
                          'rest_world_matrix': chair_world.tolist(), 'collider_paths_preserved': [str(p.GetPath()) for p in chair_colliders],
                          'world_joint': False, 'material_changed': False, 'approximation': 'Single rigid compound chair; casters have no separately simulated bearings or swivel axes'},
                'initial_chair_overlap_audit': {'method': 'Conservative body proxy vs original chair collider world AABB; not native contact proof', 'overlaps_over1mm': overlap_checks},
                'parameter_scope': 'Approximate adult65kg partition, dimensions and bounded relative muscle PD, not calibrated human biomechanics/injury model',
                'drive_units': {'USD_angles': 'degree', 'conversion': 'USD stiffness/damping = SI Nm/rad or Nms/rad times pi/180; torque cap remains Nm',
                                'angular_swings_YZ_have_same_PD': True, 'references': [UNITS_SOURCE, D6_SOURCE]},
                'native_validation_pending': True, 'Kit_launched': False, 'training_started': False}
    meta_path = output.with_name('reactive_human_metadata.json')
    meta_path.write_text(json.dumps(metadata, indent=2)+'\n')
    # CPU schema and initial joint-anchor checks, not physical settling.
    check = Usd.Stage.Open(str(output))
    assert not check.GetPrimAtPath(OLD_PERSON).IsActive()
    for body in bodies.values():
        prim = check.GetPrimAtPath(body['path'])
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI) and not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
        # Plain usd-core does not register Isaac's Physx plugin schemas. Check
        # the authored API token; native PhysX registration is a later gate.
        assert 'PhysxContactReportAPI' in prim.GetMetadata('apiSchemas').GetAddedOrExplicitItems()
        assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() > 0.
    for joint in joints.values():
        a = np.array(bodies[joint['parent_body']]['rest_world_matrix']) @ np.r_[joint['local_pos0'], 1.]
        b = np.array(bodies[joint['child_body']]['rest_world_matrix']) @ np.r_[joint['local_pos1'], 1.]
        assert np.linalg.norm(a-b) < 1.e-6
        assert UsdPhysics.Joint(check.GetPrimAtPath(joint['path'])).GetBody0Rel().GetTargets()
    print(json.dumps({'output': str(output), 'metadata': str(meta_path), 'bodies': len(bodies), 'joints': len(joints),
                      'human_mass_kg': total_mass_kg, 'dynamic_chair': dynamic_chair, 'initial_clearance_m': initial_vertical_clearance,
                      'CPU_schema_and_anchors_passed': True, 'initial_proxy_chair_AABB_overlaps': overlap_checks, 'native_pending': True}))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'reactive_human.usda')
    parser.add_argument('--data', type=Path, default=HERE/'ragdoll_skin_data.npz')
    parser.add_argument('--manifest', type=Path, default=HERE/'ragdoll_skin_manifest.json')
    parser.add_argument('--base-room', type=Path, default=HERE.parent/'seated_delivery_v2_realistic/office_training_plane.usdc')
    parser.add_argument('--total-mass-kg', type=float, default=65.)
    parser.add_argument('--initial-vertical-clearance', type=float, default=.08)
    parser.add_argument('--dynamic-chair', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    build(args.output, args.data, args.manifest, args.base_room, args.total_mass_kg, args.initial_vertical_clearance, args.dynamic_chair)


if __name__ == '__main__': main()
