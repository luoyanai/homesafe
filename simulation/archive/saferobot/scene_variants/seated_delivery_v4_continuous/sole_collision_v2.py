"""Evaluation-only outsole fidelity: retain four support balls and add the shoe.

Original point-support balls do not cover the visible heel or side edge at
pitch/roll. The additional collision shell uses the original shoe mesh, not
an enlarged invisible platform. No mass, inertia, joint, drive or state edit.
"""
from pathlib import Path
import hashlib


def build(original, destination):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Vt
    import numpy as np
    original, destination = Path(original).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    stage = Usd.Stage.CreateNew(str(destination))
    stage.GetRootLayer().subLayerPaths = [str(original)]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/g1_29dof_with_hand_rev_1_0'))
    protected_names = ('physics:mass','physics:centerOfMass','physics:diagonalInertia','physics:principalAxes')
    def protected():
        return {str(p.GetPath())+'/'+a.GetName():str(a.Get())
                for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies())
                for a in p.GetAttributes() if a.HasAuthoredValueOpinion() and
                (a.GetName() in protected_names or a.GetName().startswith('drive:'))}
    before = protected()
    changes = []
    cache = UsdGeom.XformCache()
    for side in ('left','right'):
        root = '/g1_29dof_with_hand_rev_1_0/'+side+'_ankle_roll_link'
        collision_scope = stage.GetPrimAtPath(root+'/collisions')
        parent = collision_scope
        while parent and not parent.IsInstance():
            parent = parent.GetParent()
        if parent:
            parent.SetInstanceable(False)
        body = stage.GetPrimAtPath(root)
        source = stage.GetPrimAtPath(root+'/visuals/'+side+'_ankle_roll_link/mesh')
        if not source or not source.IsA(UsdGeom.Mesh):
            raise RuntimeError('Original shoe visual missing: '+str(source))
        mesh = UsdGeom.Mesh(source)
        transform = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(body)).T) @ np.asarray(cache.GetLocalToWorldTransform(source)).T
        points = np.asarray(mesh.GetPointsAttr().Get())
        points = (np.c_[points,np.ones(len(points))] @ transform.T)[:,:3]
        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        if np.linalg.det(transform[:3,:3]) < 0:
            offset = 0
            for count in counts:
                indices[offset:offset+count] = indices[offset:offset+count][::-1]
                offset += count
        # Only the outsole below the ankle housing: a full shoe shell would
        # collide with the existing ankle mechanism. Retain the native four
        # support balls and original minimum shoe surface, with no inflation.
        from scipy.spatial import ConvexHull
        points = np.unique(points[points[:,2] <= -.029], axis=0)
        hull = ConvexHull(points)
        faces = hull.simplices.copy()
        for i, face in enumerate(faces):
            p0,p1,p2 = points[face]
            if np.dot(np.cross(p1-p0,p2-p0),hull.equations[i,:3]) < 0:
                faces[i] = face[::-1]
        used = np.unique(faces)
        remap = np.full(len(points),-1,int);remap[used] = np.arange(len(used))
        points = points[used];faces = remap[faces]
        counts = [3]*len(faces);indices = faces.reshape(-1).tolist()
        target = UsdGeom.Mesh.Define(stage,root+'/collisions/OutsoleSafetyShell')
        target.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        target.CreateFaceVertexCountsAttr(counts)
        target.CreateFaceVertexIndicesAttr(indices)
        target.CreateSubdivisionSchemeAttr('none')
        target.CreateVisibilityAttr('invisible')
        prim = target.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexDecomposition')
        api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
        api.CreateMaxConvexHullsAttr(4)
        api.CreateHullVertexLimitAttr(64)
        api.CreateShrinkWrapAttr(True)
        api.CreateErrorPercentageAttr(.1)
        api.CreateVoxelResolutionAttr(1000000)
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateContactOffsetAttr(.002)
        collision.CreateRestOffsetAttr(0.)
        spheres = [p for p in Usd.PrimRange(body) if p.IsA(UsdGeom.Sphere) and p.HasAPI(UsdPhysics.CollisionAPI)]
        if len(spheres)!=4:
            raise RuntimeError('Expected exactly four unchanged original foot spheres')
        material,_ = UsdShade.MaterialBindingAPI(spheres[0]).ComputeBoundMaterial('physics')
        if material:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics')
        changes.append({'side':side,'source_visual':str(source.GetPath()),'additional_collider':str(prim.GetPath()),
                        'vertices':len(points),'body_local_bounds_m':[points.min(0).tolist(),points.max(0).tolist()],
                        'original_support_balls_retained':4,'physical_material':str(material.GetPath()) if material else 'same inherited default',
                        'sole_upper_bound_z_m':-.029,'max_convex_hulls':4,'contact_offset_m':.002,'rest_offset_m':0.})
    assert before==protected(), 'Mass, inertia or actuator properties changed'
    stage.GetRootLayer().Save()
    assert digest==hashlib.sha256(original.read_bytes()).hexdigest()
    return {'revision':'sole_collision_v2','original_asset':str(original),'original_sha256':digest,
            'evaluation_asset':str(destination),'evaluation_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
            'changes':changes,'mass_inertia_drives_unchanged':True,'robot_visible_geometry_unchanged':True,
            'runtime_state_force_writes':False,'not_a_policy_or_training_change':True}
