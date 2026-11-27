"""Evaluation-only collision accuracy for the existing bottle geometry.

No mass, inertia, friction, contact impulse cap or body state changes. CCD is
authored at spawn, before native physics initialization. Robot/human/caster
settings are deliberately untouched; post-fall motors are handled separately.
"""

def spawn_bottle_with_ccd(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from isaaclab.sim.spawners.shapes.shapes import spawn_cylinder
    from pxr import PhysxSchema, UsdPhysics
    prim = spawn_cylinder(prim_path, cfg, translation=translation,
                          orientation=orientation, **kwargs)
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('Expected original bottle root rigid body')
    api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    api.CreateEnableCCDAttr(True)
    api.CreateEnableSpeculativeCCDAttr(True)
    return prim


def configure(cfg):
    old = {}
    for name in ('bottle_right', 'bottle_left'):
        spawn = getattr(cfg.scene, name).spawn
        old[name] = {'radius_m': spawn.radius, 'height_m': spawn.height,
                     'mass_kg': spawn.mass_props.mass,
                     'position_iterations': spawn.rigid_props.solver_position_iteration_count,
                     'velocity_iterations': spawn.rigid_props.solver_velocity_iteration_count}
        spawn.func = spawn_bottle_with_ccd
        spawn.rigid_props.solver_position_iteration_count = 32
        spawn.rigid_props.solver_velocity_iteration_count = 8
    previous_ccd = cfg.sim.physx.enable_ccd
    cfg.sim.physx.enable_ccd = True
    return {'previous': old, 'previous_scene_ccd': previous_ccd,
            'scene_ccd': True, 'bottle_sweep_and_speculative_ccd': True,
            'bottle_position_velocity_iterations': [32, 8],
            'robot_human_caster_solver_unchanged': True,
            'mass_geometry_material_impulse_limits_unchanged': True,
            'physics_dt_unchanged_s': cfg.sim.dt,
            'reference': 'https://docs.isaacsim.omniverse.nvidia.com/5.1.0/physics/simulation_fundamentals.html'}


def readback(raw):
    from pxr import PhysxSchema
    result = {}
    for name in ('bottle_right', 'bottle_left'):
        obj = raw.scene[name]
        prim = raw.scene.stage.GetPrimAtPath(obj.cfg.prim_path.replace('env_.*', 'env_0'))
        api = PhysxSchema.PhysxRigidBodyAPI(prim)
        result[name] = {'path': str(prim.GetPath()),
                        'sweep_ccd': api.GetEnableCCDAttr().Get(),
                        'speculative_ccd': api.GetEnableSpeculativeCCDAttr().Get(),
                        'position_iterations': api.GetSolverPositionIterationCountAttr().Get(),
                        'velocity_iterations': api.GetSolverVelocityIterationCountAttr().Get(),
                        'native_mass_kg': obj.root_physx_view.get_masses().cpu().tolist(),
                        'native_inertia': obj.root_physx_view.get_inertias().cpu().tolist()}
        if not result[name]['sweep_ccd'] or not result[name]['speculative_ccd']:
            raise RuntimeError('Requested bottle CCD was not authored')
    return result
