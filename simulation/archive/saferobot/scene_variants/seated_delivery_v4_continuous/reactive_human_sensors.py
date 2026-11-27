"""Resolve explicit physical robot bodies after the complete native scene spawns.

PhysX filters are one entry per pattern per environment. A broad Robot/* filter
is invalid because it matches many bodies; it can misleadingly return zeros.
"""
from isaaclab.sensors import ContactSensor


class HumanRobotContactSensor(ContactSensor):
    def _initialize_impl(self):
        import omni.usd
        from pxr import Usd, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        robot = stage.GetPrimAtPath('/World/envs/env_0/Robot')
        paths = []
        for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            colliders = [x for x in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
                         if x.HasAPI(UsdPhysics.CollisionAPI)
                         and UsdPhysics.CollisionAPI(x).GetCollisionEnabledAttr().Get() is not False]
            if colliders:
                paths.append(str(prim.GetPath()))
        if len(paths) < 20:
            raise RuntimeError('Robot physical contact body resolution failed: '+str(paths))
        self.cfg.filter_prim_paths_expr = paths
        super()._initialize_impl()
        if self.contact_physx_view.filter_count != len(paths):
            raise RuntimeError('Physical filter count does not match explicit robot body paths')
