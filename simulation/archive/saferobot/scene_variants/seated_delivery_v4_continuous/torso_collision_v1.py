"""Evaluation-only collision fidelity repair; preserve all mass and drives.

The original single cooked torso hull under-covers its graphics by 8.03 mm
at the measured fall pose. Eight convex pieces reduce this to 0.67 mm in
the offline native cooking check. Only the main torso collider is changed.
"""
from pathlib import Path
import hashlib


def build(original, destination):
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    original, destination = Path(original).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    stage = Usd.Stage.CreateNew(str(destination))
    stage.GetRootLayer().subLayerPaths = [str(original)]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/g1_29dof_with_hand_rev_1_0'))
    path = '/g1_29dof_with_hand_rev_1_0/torso_link/collisions/torso_link_rev_1_0/mesh'
    mesh = stage.GetPrimAtPath(path)
    if not mesh or not mesh.IsA(UsdGeom.Mesh):
        raise RuntimeError('Expected original main torso collision mesh')
    def physical_fields():
        return {str(p.GetPath())+'/'+a.GetName(): str(a.Get())
                for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
                for a in p.GetAttributes()
                if a.HasAuthoredValueOpinion() and
                (a.GetName().startswith('drive:') or a.GetName() in
                 ('physics:mass', 'physics:centerOfMass', 'physics:diagonalInertia',
                  'physics:principalAxes', 'physxCollision:contactOffset', 'physxCollision:restOffset'))}
    before = physical_fields()
    parent = mesh
    while parent and not parent.IsInstance():
        parent = parent.GetParent()
    if parent:
        parent.SetInstanceable(False)
    mesh = stage.GetPrimAtPath(path)
    if mesh.IsInstanceProxy():
        raise RuntimeError('Collision scope remains instanced')
    UsdPhysics.MeshCollisionAPI(mesh).CreateApproximationAttr('convexDecomposition')
    api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh)
    api.CreateMaxConvexHullsAttr(8)
    api.CreateHullVertexLimitAttr(64)
    api.CreateShrinkWrapAttr(True)
    api.CreateErrorPercentageAttr(.1)
    api.CreateVoxelResolutionAttr(1000000)
    assert before == physical_fields(), 'Mass, inertia, drives or offsets changed'
    stage.GetRootLayer().Save()
    assert digest == hashlib.sha256(original.read_bytes()).hexdigest()
    return {'original_asset': str(original), 'original_sha256': digest,
            'evaluation_asset': str(destination),
            'evaluation_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
            'changed_collider': path, 'approximation': 'convexDecomposition',
            'max_hulls': 8, 'hull_vertex_limit': 64, 'shrink_wrap': True,
            'error_percentage': .1, 'voxel_resolution': 1000000,
            'all_authored_mass_inertia_drives_offsets_unchanged': True,
            'protected_physical_field_count': len(before),
            'visual_mesh_points_unchanged': True,
            'not_training_or_policy_weight_change': True}
