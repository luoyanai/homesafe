"""CPU conservative collider-box clearance checks; no simulator state writes.

Robot/room collision shapes are enclosed by oriented boxes. The reported
separation is a lower bound on geometric clearance, and a negative value means
enclosing boxes overlap, not proof that the original meshes intersect. Contact
force termination remains the physical collision criterion.
"""
from __future__ import annotations
import numpy as np


def quaternion_matrix(q):
    w,x,y,z=np.asarray(q,dtype=float)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def _box(prim,relative_to=None):
    from pxr import Gf,UsdGeom
    xf=UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    if relative_to is not None:xf*=UsdGeom.XformCache().GetLocalToWorldTransform(relative_to).GetInverse()
    typ=prim.GetTypeName()
    if typ=='Mesh':points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
    elif typ=='Cube':points=np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])*UsdGeom.Cube(prim).GetSizeAttr().Get()/2
    elif typ=='Sphere':points=np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])*UsdGeom.Sphere(prim).GetRadiusAttr().Get()
    elif typ in ('Cylinder','Capsule'):
        shape=getattr(UsdGeom,typ)(prim);radius=shape.GetRadiusAttr().Get()
        half=shape.GetHeightAttr().Get()/2+(radius if typ=='Capsule' else 0.)
        axis={'X':0,'Y':1,'Z':2}[shape.GetAxisAttr().Get()]
        ext=np.full(3,radius);ext[axis]=half
        points=np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])*ext
    else:return None
    if not len(points):return None
    minimum,maximum=points.min(0),points.max(0)
    center=np.array(xf.Transform(Gf.Vec3d(*((minimum+maximum)/2))))
    linear=np.asarray(xf)[:3,:3].T
    scales=np.linalg.norm(linear,axis=0)
    return center,linear/scales,scales*(maximum-minimum)/2


class ColliderClearance:
    def __init__(self,robot_usd,room_usd,physics_variant='PhysX'):
        from pxr import Usd,UsdPhysics
        self.robot=Usd.Stage.Open(str(robot_usd));root=self.robot.GetDefaultPrim()
        self.robot.SetEditTarget(self.robot.GetSessionLayer())
        for key,value in {'Physics':physics_variant,'Sensor':'None','left_hand':'ThreeFinger','right_hand':'ThreeFinger'}.items():
            root.GetVariantSet(key).SetVariantSelection(value)
        self.body_boxes=[]
        for body in Usd.PrimRange(root):
            if not body.HasAPI(UsdPhysics.RigidBodyAPI):continue
            for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
                if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    box=_box(prim,body)
                    if box is not None:self.body_boxes.append((body.GetName(),str(prim.GetPath()),box))
        self.room=Usd.Stage.Open(str(room_usd));self.room_boxes=[]
        for prim in self.room.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetName() in ('Floor','PlaneCollider'):continue
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
            box=_box(prim)
            if box is not None:self.room_boxes.append((str(prim.GetPath()),box))

    def measure(self,body_names,positions,quaternions):
        poses={name:(np.asarray(pos),quaternion_matrix(q)) for name,pos,q in zip(body_names,positions,quaternions)}
        minimum=float('inf');pair=None;floor_minima={}
        for name,path,(local_center,local_rotation,half) in self.body_boxes:
            if name not in poses:continue
            position,rotation=poses[name];center=position+rotation@local_center;axes=rotation@local_rotation
            floor_minima[name]=min(floor_minima.get(name,float('inf')),float(center[2]-np.abs(axes[2])@half))
            for other,(c2,a2,h2) in self.room_boxes:
                distance=np.linalg.norm(c2-center)
                if distance-np.linalg.norm(half)-np.linalg.norm(h2)>minimum:continue
                vectors=np.concatenate((axes.T,a2.T,np.cross(axes.T[:,None,:],a2.T[None,:,:]).reshape(-1,3)))
                lengths=np.linalg.norm(vectors,axis=1);vectors=vectors[lengths>1e-8]/lengths[lengths>1e-8,None]
                gap=np.abs(vectors@(c2-center))-np.abs(vectors@axes)@half-np.abs(vectors@a2)@h2
                separation=float(gap.max())
                if separation<minimum:minimum=separation;pair={'body':name,'robot_shape':path,'room_shape':other}
        return {'minimum_enclosing_box_separation_m':minimum,'closest_pair':pair,
                'collider_box_bottom_z_m':floor_minima}
