"""Contact-driven render-only water clearance and ballistic splash, never fluid physics.

Only water visual mesh topology and nonphysical droplet transforms are authored.
Native articulation/contact state is read, never written. No prerecorded timing.
"""
import hashlib
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, UsdPhysics, Gf, Sdf, Vt


def hull(points):
    p=sorted(set(map(tuple,np.asarray(points))))
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lo=[];hi=[]
    for a in p:
        while len(lo)>1 and cross(lo[-2],lo[-1],a)<=0:lo.pop()
        lo.append(a)
    for a in reversed(p):
        while len(hi)>1 and cross(hi[-2],hi[-1],a)<=0:hi.pop()
        hi.append(a)
    return np.asarray(lo[:-1]+hi[:-1])


def rotation(q):
    w,x,y,z=np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def _exact_sat(tri,poly,margin=.001):
    """Convex SAT with 1mm Minkowski clearance; includes edge intersections."""
    keep=np.ones(len(tri),bool)
    for edge in np.roll(poly,-1,axis=0)-poly:
        axis=np.array([-edge[1],edge[0]]);axis/=max(np.linalg.norm(axis),1e-15)
        a=tri@axis;b=poly@axis
        keep &= (a.max(1)>=b.min()-margin)&(a.min(1)<=b.max()+margin)
    # Triangle axes vary per triangle.
    for i in range(3):
        edge=tri[:,(i+1)%3]-tri[:,i];axis=np.stack([-edge[:,1],edge[:,0]],1);axis/=np.maximum(np.linalg.norm(axis,axis=1)[:,None],1e-15)
        a=np.einsum('nij,nj->ni',tri,axis);b=poly@axis.T
        keep &= (a.max(1)>=b.min(0)-margin)&(a.min(1)<=b.max(0)+margin)
    return keep


def overlaps(tri,poly,margin=.001):
    """Conservative AABB broadphase, exactly the v1 SAT on candidates."""
    # v1 inflates separating intervals by margin. At sharp polygon corners,
    # its effective miter extends farther than margin along world X/Y.
    # Bound the polygon offset miters so broadphase cannot reject a v1 hit.
    edges=np.roll(poly,-1,axis=0)-poly
    lengths=np.linalg.norm(edges,axis=1)
    if np.any(lengths<1e-14):return _exact_sat(tri,poly,margin)
    normals=np.stack([edges[:,1],-edges[:,0]],axis=1)/lengths[:,None]
    previous=np.roll(normals,1,axis=0);denominator=1+np.sum(previous*normals,axis=1)
    if np.any(denominator<1e-12):return _exact_sat(tri,poly,margin)
    pad=float(np.max(np.linalg.norm(margin*(previous+normals)/denominator[:,None],axis=1)))+1e-12
    lo=poly.min(0)-pad;hi=poly.max(0)+pad
    candidates=np.all(tri.max(1)>=lo,axis=1)&np.all(tri.min(1)<=hi,axis=1)
    result=np.zeros(len(tri),bool)
    if candidates.any():result[candidates]=_exact_sat(tri[candidates],poly,margin)
    return result


def contains(poly,p):
    a=np.asarray(poly);b=np.roll(a,-1,axis=0);x,y=p
    crossing=(a[:,1]>y)!=(b[:,1]>y)
    aa=a[crossing];bb=b[crossing]
    return bool(np.count_nonzero(x<(bb[:,0]-aa[:,0])*(y-aa[:,1])/(bb[:,1]-aa[:,1])+aa[:,0])%2)


def subdivide(tri,spacing=.006):
    """Split longest edges, retaining the source boundary and surface exactly."""
    pending=list(np.asarray(tri));done=[]
    while pending:
        t=pending.pop();length=np.linalg.norm(t-np.roll(t,-1,axis=0),axis=1);i=int(length.argmax())
        if length[i]<=spacing:done.append(t);continue
        j=(i+1)%3;k=(i+2)%3;m=(t[i]+t[j])*.5
        pending.extend([np.array([t[i],m,t[k]]),np.array([m,t[j],t[k]])])
    return np.asarray(done)


class WaterContactVisual:
    def __init__(self,raw,water_audit):
        self.raw=raw;self.stage=raw.scene.stage;self.audit=water_audit;self.last_t=None;self.prev_contact=[False,False];self.last_emit=[-1e9,-1e9];self.total=0;self.masked=0;self.recent_events=[];self.trigger_events=[];self.layer_masks={};self.last_masks={};self.cached_normals={}
        self.root=water_audit['material'].split('/Room/Looks/')[0]+'/VisualWaterStain'
        self.floor=float(water_audit['water_visual_bounds_world_m'][0][2])-.000035
        self.layers=[];self.boundaries=[];self.particles=[];self.pool=[];cache=UsdGeom.XformCache()
        # Derive native feet from the composed stage, including instance proxies.
        self.feet=[]
        for side in ('left','right'):
            candidates=[p for p in self.stage.Traverse() if p.GetName()==side+'_ankle_roll_link' and p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(candidates)!=1:raise ValueError('Exactly one native foot required: '+side)
            link=candidates[0];inv=cache.GetLocalToWorldTransform(link).GetInverse();points=[]
            for p in Usd.PrimRange(link,Usd.TraverseInstanceProxies()):
                if p.IsA(UsdGeom.Mesh) and '/visuals/' in str(p.GetPath()):
                    tr=cache.GetLocalToWorldTransform(p)*inv;points.extend([list(tr.Transform(Gf.Vec3d(*v))) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()])
            if not points:raise ValueError('Native foot visual mesh required')
            points=np.asarray(points)
            from scipy.spatial import ConvexHull
            self.feet.append(points[ConvexHull(points).vertices])
        for p in list(self.stage.GetPrimAtPath(self.root).GetChildren()):
            if not p.IsA(UsdGeom.Mesh):continue
            mesh=UsdGeom.Mesh(p);points=np.asarray(mesh.GetPointsAttr().Get(),float)
            # v2 first five 96-vertex rings are exactly its upper surface.
            if len(points)<480:raise ValueError('Expected v2 radial stain topology')
            source=[]
            for r in range(4):
                for i in range(96):
                    a=r*96+i;b=(r+1)*96+i;c=(r+1)*96+(i+1)%96;d=r*96+(i+1)%96
                    source.extend([points[[a,b,c]],points[[a,c,d]]])
            tri=subdivide(source);vertices=tri.reshape(-1,3);indices=np.arange(len(vertices),dtype=np.int32).reshape(-1,3)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)));mesh.GetFaceVertexCountsAttr().Set([3]*len(indices));mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices.ravel()));mesh.GetNormalsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0,0,1)]*len(vertices)));mesh.SetNormalsInterpolation('vertex');mesh.GetDoubleSidedAttr().Set(True)
            pv=UsdGeom.PrimvarsAPI(mesh);st=pv.GetPrimvar('st');opacity=pv.GetPrimvar('wetOpacity')
            if st:
                old=np.asarray(st.ComputeFlattened());A=np.c_[points[:,:2],np.ones(len(points))];uv=np.linalg.lstsq(A,old,rcond=None)[0];st.Set(Vt.Vec2fArray.FromNumpy((np.c_[vertices[:,:2],np.ones(len(vertices))]@uv).astype(np.float32)))
            if opacity:
                boundary=points[384:480,:2];center=points[0,:2];angle=np.arctan2(boundary[:,1]-center[1],boundary[:,0]-center[0]);order=np.argsort(angle);v=vertices[:,:2]-center;theta=np.arctan2(v[:,1],v[:,0]);rad=np.interp(theta,np.r_[angle[order]-2*np.pi,angle[order],angle[order]+2*np.pi],np.tile(np.linalg.norm(boundary-center,axis=1)[order],3));opacity.Set(Vt.FloatArray.FromNumpy(np.clip((1-np.linalg.norm(v,axis=1)/rad)/.04,0,1).astype(np.float32)))
            self.cached_normals[len(self.layers)]=Vt.Vec3fArray([Gf.Vec3f(0,0,1)]*len(vertices))
            self.layers.append((mesh,tri[:,:,:2],indices));
            if not p.GetName().startswith('WetWood_'):self.boundaries.append(points[384:480,:2].copy())
        for p in Usd.PrimRange(self.stage.GetPrimAtPath(self.root)):
            if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetInput('thin_walled'):UsdShade.Shader(p).GetInput('thin_walled').Set(True)
        # Independent closed-volume droplets; retarget every copied connection.
        source=Sdf.Path(self.root+'/Materials/ClearWater');target=Sdf.Path(self.root+'/Materials/SplashWater')
        Sdf.CopySpec(self.stage.Flatten(),source,self.stage.GetEditTarget().GetLayer(),target)
        for p in Usd.PrimRange(self.stage.GetPrimAtPath(target)):
            for attr in p.GetAttributes():
                if attr.GetConnections():attr.SetConnections([q.ReplacePrefix(source,target) for q in attr.GetConnections()])
            if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetInput('thin_walled'):UsdShade.Shader(p).GetInput('thin_walled').Set(False)
        material=UsdShade.Material(self.stage.GetPrimAtPath(target))
        self.water_bounds=[(tri.min(axis=(0,1)),tri.max(axis=(0,1))) for _,tri,_ in self.layers]
        for i in range(18):
            s=UsdGeom.Sphere.Define(self.stage,self.root+'/ContactSplash/Droplet'+str(i));s.CreateRadiusAttr(.0027);op=s.AddTranslateOp();UsdShade.MaterialBindingAPI.Apply(s.GetPrim()).Bind(material);s.CreateVisibilityAttr('invisible');self.pool.append((s,op))

    def _native_record(self):
        robot=self.raw.scene['robot'];names=list(robot.body_names);ids=[names.index(s+'_ankle_roll_link') for s in ('left','right')]
        def cpu(x):return x.detach().cpu().numpy()
        states=cpu(robot.data.body_state_w[0]);sensor=self.raw.scene['body_contacts'];sn=list(sensor.body_names);forces=cpu(sensor.data.net_forces_w[0]);f=[forces[sn.index(s+'_ankle_roll_link')].tolist() for s in ('left','right')]
        return {'simulated_seconds':float(self.raw.sim.current_time),'robot_body_state_world':states,'foot_contact_force_world_N':[f]},ids

    def step(self,record=None):
        if record is None:record,ids=self._native_record()
        else:
            names=getattr(self.raw.scene['robot'],'body_names',None)
            ids=[list(names).index(s+'_ankle_roll_link') for s in ('left','right')] if names is not None else [18,19]
        t=float(record['simulated_seconds'])
        if self.last_t is not None and t<=self.last_t:return self.status() # paused physics never emits
        states=record['robot_body_state_world'];forces=np.asarray(record['foot_contact_force_world_N'])[0];footprints=[]
        for j,idx in enumerate(ids):
            state=np.asarray(states[idx]);world=self.feet[j]@rotation(state[3:7]).T+state[:3];poly=hull(world[:,:2]);contact=np.linalg.norm(forces[j])>1.;low=world[:,2].min()<=self.floor+.003
            intersects=any(np.all(poly.max(0)>=lo) and np.all(poly.min(0)<=hi) for lo,hi in self.water_bounds)
            if low and intersects:footprints.append(poly)
            speed=np.linalg.norm(state[7:9]);descending=state[9]<-.025
            if low and intersects and contact and (not self.prev_contact[j] or descending or speed>.06) and t-self.last_emit[j]>.16:
                candidates=[(a+b)*.5 for a,b in zip(poly,np.roll(poly,-1,axis=0))];wet=[p for p in candidates if any(contains(b,p) for b in self.boundaries)]
                if wet:
                    # Edge positions are displaced 4–5.5mm outward, clear of the sole mask.
                    center=poly.mean(0)
                    trigger={'time':t,'foot':('left','right')[j],'contact_N':float(np.linalg.norm(forces[j])),'emitted':0}
                    for k,edge_index in enumerate(np.linspace(0,len(wet),4,endpoint=False,dtype=int)):
                        p=wet[edge_index];d=p-center;d/=max(np.linalg.norm(d),1e-12);p=p+d*(.004+.0005*k)
                        if not any(contains(b,p) for b in self.boundaries):continue
                        velocity=np.r_[d*(.035+.012*k)+state[7:9]*.08,.45+.05*k]
                        position=np.r_[p,self.floor+.0028]
                        self.particles.append((t,position,velocity));self.total+=1;trigger['emitted']+=1
                        self.recent_events.append({'time':t,'foot':('left','right')[j],'contact_N':float(np.linalg.norm(forces[j])),'position_m':position.tolist(),'v0_m_s':velocity.tolist()})
                        self.recent_events=self.recent_events[-8:]
                    self.trigger_events.append(trigger);self.trigger_events=self.trigger_events[-8:]
                    self.last_emit[j]=t
            self.prev_contact[j]=contact
        self.masked=0
        for layer_index,(mesh,tri,indices) in enumerate(self.layers):
            lo,hi=self.water_bounds[layer_index]
            relevant=[p for p in footprints if np.all(p.max(0)>=lo) and np.all(p.min(0)<=hi)]
            if not relevant and not self.layer_masks.get(layer_index,False):continue
            mask=np.zeros(len(tri),bool)
            for p in relevant:mask|=overlaps(tri,p)
            self.layer_masks[layer_index]=bool(mask.any())
            self.masked+=int(mask.sum())
            previous_mask=self.last_masks.get(layer_index)
            if previous_mask is not None and np.array_equal(mask,previous_mask):continue
            self.last_masks[layer_index]=mask.copy()
            active=indices[~mask];mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(active),3,np.int32)));mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(active.ravel()));mesh.GetNormalsAttr().Set(self.cached_normals[layer_index]);mesh.SetNormalsInterpolation('vertex')
        alive=[]
        for birth,p,v in self.particles:
            age=t-birth;position=p+v*age+np.array([0,0,-4.905*age*age])
            if age<.30 and position[2]>=self.floor+.0027:alive.append((birth,p,v))
        self.particles=alive[-len(self.pool):]
        for i,(sphere,op) in enumerate(self.pool):
            sphere.GetVisibilityAttr().Set('inherited' if i<len(self.particles) else 'invisible')
            if i<len(self.particles):
                birth,p,v=self.particles[i];age=t-birth;op.Set(Gf.Vec3d(*(p+v*age+np.array([0,0,-4.905*age*age]))))
        self.last_t=t
        return self.status()

    def status(self):
        return {'version':3,'physics_writes':False,'method':'native-foot convex footprint water clearance + contact-driven ballistic visual droplets; non-SPH','gravity_m_s2':9.81,'grid_max_edge_m':.006,'foot_clearance_margin_m':.001,'sole_activation_height_m':.003,'active_droplets':len(self.particles),'total_emitted':self.total,'masked_triangles':self.masked,'simulated_seconds':self.last_t,'droplet_radius_m':.0027,'recent_trigger_events':list(self.trigger_events),'recent_emit_events':list(self.recent_events),'foot_hull_vertex_counts':[len(p) for p in self.feet],'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
