"""Unvalidated, default-off runtime USD experiment; not installed by a runner.

Call step(floor.step()) before the ensuing physics step. Only the actual floor
pulse's latched trigger permits authoring. USD readback is NOT native solver/CCD
verification. No simulation, physics-view rebuild, state write, forces, training,
spawn override, or scene-wide CCD configuration occurs here.

Local 107.3.26 schema exposes speculative CCD and iteration attributes. Local
RigidBodyView exposes mass/inertia/material getters but no CCD/iteration getters
or setters. Runtime propagation and Cylinder support therefore remain unproven.
The speculative option deliberately stays separate from sweep CCD: sweep CCD is
never enabled here. Do not present this module as an accepted physical fix.
"""


class FloorTriggeredContactIntegrity:
    def __init__(self, raw, *, enabled=False, speculative_ccd=True,
                 position_iterations=32, velocity_iterations=8):
        if not 1 <= position_iterations <= 255 or not 0 <= velocity_iterations <= 255:
            raise ValueError('PhysX iteration count outside schema range')
        self.raw = raw
        self.enabled = bool(enabled)
        self.speculative_ccd = bool(speculative_ccd)
        self.position_iterations = int(position_iterations)
        self.velocity_iterations = int(velocity_iterations)
        self.trigger_time_s = None
        self.before = None
        self.after_authoring = None
        self.latest_readback = None
        self._views = {}

    def _read(self):
        from pxr import PhysxSchema
        result = {}
        for name in ('bottle_right', 'bottle_left'):
            obj = self.raw.scene[name]
            view = obj.root_physx_view
            previous = self._views.setdefault(name, view)
            if previous is not view:
                raise RuntimeError('Bottle physics view changed during contact experiment')
            prim = self.raw.scene.stage.GetPrimAtPath(
                obj.cfg.prim_path.replace('env_.*', 'env_0'))
            if not prim or not prim.IsValid():
                raise RuntimeError('Bottle prim unavailable')
            api = PhysxSchema.PhysxRigidBodyAPI(prim)
            import math
            transforms = view.get_transforms().cpu().tolist()
            velocities = view.get_velocities().cpu().tolist()
            if not all(math.isfinite(v) for row in transforms + velocities for v in row):
                raise RuntimeError('Non-finite native bottle state')
            if any(abs(sum(v*v for v in row[3:7]) - 1.) > .01 for row in transforms):
                raise RuntimeError('Native bottle quaternion is not unit length')
            result[name] = {
                'prim_path': str(prim.GetPath()),
                'usd_sweep_ccd': api.GetEnableCCDAttr().Get(),
                'usd_speculative_ccd': api.GetEnableSpeculativeCCDAttr().Get(),
                'usd_position_iterations': api.GetSolverPositionIterationCountAttr().Get(),
                'usd_velocity_iterations': api.GetSolverVelocityIterationCountAttr().Get(),
                'native_mass': view.get_masses().cpu().tolist(),
                'native_inertia': view.get_inertias().cpu().tolist(),
                'native_material_properties': view.get_material_properties().cpu().tolist(),
                'native_contact_offsets': view.get_contact_offsets().cpu().tolist(),
                'native_rest_offsets': view.get_rest_offsets().cpu().tolist(),
                'observed_native_transforms': transforms,
                'observed_native_velocities': velocities,
                'native_state_finite_and_quaternion_unit': True,
            }
        return result

    def step(self, floor_state):
        # Disabled means no imports, native reads, or USD edits.
        if not self.enabled:
            return self.status()
        if self.trigger_time_s is not None:
            self.latest_readback = self.verify_preserved_properties()
            return self.status()
        if not floor_state.get('enabled') or floor_state.get('trigger_time_s') is None:
            return self.status()
        from pxr import PhysxSchema
        self.before = self._read()
        for row in self.before.values():
            prim = self.raw.scene.stage.GetPrimAtPath(row['prim_path'])
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateEnableSpeculativeCCDAttr().Set(self.speculative_ccd)
            api.CreateSolverPositionIterationCountAttr().Set(self.position_iterations)
            api.CreateSolverVelocityIterationCountAttr().Set(self.velocity_iterations)
        self.trigger_time_s = float(floor_state['trigger_time_s'])
        self.after_authoring = self._read()
        self.verify_preserved_properties(self.after_authoring)
        return self.status()

    def verify_preserved_properties(self, readback=None):
        if self.before is None:
            return None
        current = self._read() if readback is None else readback
        for name, baseline in self.before.items():
            for key in baseline:
                if key.startswith('native_') or key == 'usd_sweep_ccd':
                    if current[name][key] != baseline[key]:
                        raise RuntimeError(f'Preserved property changed: {name}.{key}')
        return current

    def status(self):
        return {
            'enabled': self.enabled, 'trigger_time_s': self.trigger_time_s,
            'before': self.before, 'immediate_usd_and_native_readback': self.after_authoring,
            'latest_post_step_readback': self.latest_readback,
            'requested_speculative_ccd': self.speculative_ccd,
            'requested_solver_iterations': [self.position_iterations, self.velocity_iterations],
            'native_ccd_and_solver_effect_verified': False,
            'cylinder_speculative_ccd_support_verified': False,
            'needs_independent_runtime_probe': True,
            'changes_are_disclosed_numerical_contact_parameters': True,
            'no_state_force_mass_inertia_material_or_geometry_writes': True,
        }
