"""CPU USD collision-point bounds for reference diagnostics, not a PhysX test."""
from __future__ import annotations
import itertools
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
from scipy.spatial import ConvexHull
from scipy.optimize import linprog


def collision_points(kin):
    cache=UsdGeom.XformCache();result={}
    for prim in Usd.PrimRange(kin.stage.GetDefaultPrim(),Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        owners=[name for name,path in kin.paths.items() if str(prim.GetPath()).startswith(path+'/')]
        if not owners:continue
        body=max(owners,key=lambda name:len(kin.paths[name]));kind=prim.GetTypeName()
        if kind=='Mesh':points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),float)
        elif kind=='Cube':
            radius=float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
            points=np.array(list(itertools.product([-radius,radius],repeat=3)))
        elif kind=='Sphere':
            r=float(UsdGeom.Sphere(prim).GetRadiusAttr().Get());points=[]
            for a in np.linspace(0,np.pi,17):
                for b in np.linspace(0,2*np.pi,32,endpoint=False):points.append([r*np.sin(a)*np.cos(b),r*np.sin(a)*np.sin(b),r*np.cos(a)])
            points=np.asarray(points)
        elif kind=='Cylinder':
            shape=UsdGeom.Cylinder(prim);r=float(shape.GetRadiusAttr().Get());h=float(shape.GetHeightAttr().Get())/2
            points=np.array([[r*np.cos(a),r*np.sin(a),z] for z in [-h,h] for a in np.linspace(0,2*np.pi,64,endpoint=False)])
            axis=shape.GetAxisAttr().Get()
            if axis=='X':points=points[:,[2,0,1]]
            if axis=='Y':points=points[:,[0,2,1]]
        else:continue
        mesh_world=np.asarray(cache.GetLocalToWorldTransform(prim)).T
        body_world=np.asarray(cache.GetLocalToWorldTransform(kin.stage.GetPrimAtPath(kin.paths[body]))).T
        local=np.linalg.inv(body_world)@mesh_world
        points=points@local[:3,:3].T+local[:3,3]
        result.setdefault(body,[]).append(points)
    merged={}
    for body,items in result.items():
        points=np.concatenate(items)
        try:points=points[ConvexHull(points).vertices]
        except Exception:pass
        merged[body]=points
    return merged


def world_points(kin,points,body,q,root_position,root_rotation):
    transform=kin.body_pose(body,q)
    local=points[body]@transform[:3,:3].T+transform[:3,3]
    return local@root_rotation.T+root_position


def wrist_overlap(kin,points,q):
    """Conservative convex intersection in the known wrist-shell hazard pair."""
    out=[]
    for side in ('left','right'):
        a=side+'_wrist_roll_link';b=side+'_wrist_yaw_link'
        if a not in points or b not in points:continue
        pa=world_points(kin,points,a,q,np.zeros(3),np.eye(3));pb=world_points(kin,points,b,q,np.zeros(3),np.eye(3))
        if ((pa.max(0)<pb.min(0))|(pb.max(0)<pa.min(0))).any():continue
        try:
            eq=np.concatenate((ConvexHull(pa).equations,ConvexHull(pb).equations))
            solved=linprog([0.,0.,0.,-1.],A_ub=np.column_stack((eq[:,:3],np.ones(len(eq)))),b_ub=-eq[:,3],
                           bounds=[(None,None)]*3+[(-1.,1.)],method='highs')
            if solved.success and solved.x[3]>1.e-4:out.append(dict(pair=[a,b],convex_intersection_inradius_m=float(solved.x[3])))
        except Exception as error:out.append(dict(pair=[a,b],diagnostic_error=repr(error)))
    return out
