"""One rigid-body source per filtered sensor, usable with cloned Isaac scenes.

Import/discovery is CPU/USD-only. register_contact_channels needs a running
Isaac application during scene setup, before first sim.reset. read() never
substitutes distances/net forces for filtered pair contacts.
"""
from __future__ import annotations
import json
from pathlib import Path

SCHEMA = 'saferobot.single_body_contact_channels.v1'


def _colliders(stage, body):
    from pxr import Usd, UsdPhysics
    result = []
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if owner == body:
            result.append(str(prim.GetPath()))
    return result


def discover_layout(stage, env_root='/World/envs/env_0'):
    """Use actual nearest owning rigid body, including instance-proxy shapes."""
    from pxr import Usd, UsdPhysics
    robot_root = stage.GetPrimAtPath(env_root+'/Robot')
    if not robot_root:
        raise ValueError('Robot root absent')
    rows = []
    excluded = []
    for prim in Usd.PrimRange(robot_root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            colliders = _colliders(stage, prim)
            if colliders:
                rows.append({'path': str(prim.GetPath()), 'name': prim.GetName(),
                             'colliders': colliders, 'reporter_present': 'PhysxContactReportAPI' in prim.GetAppliedSchemas()})
            else:
                excluded.append(str(prim.GetPath()))
    rows.sort(key=lambda item: item['path'])
    if len({row['name'] for row in rows}) != len(rows):
        raise ValueError('Ambiguous robot rigid-body names')
    humans = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.startswith(env_root+'/Office/ReactiveHuman/Bodies/') and prim.HasAPI(UsdPhysics.RigidBodyAPI) and _colliders(stage, prim):
            humans.append(path)
    humans.sort()
    if len(humans) != 16:
        raise ValueError(f'Expected 16 human contact bodies, got {len(humans)}')
    top = env_root+'/Office/Room/Furniture/Table1/Top/Collider'
    chair = env_root+'/Office/Room/Furniture/Chair1'
    if not stage.GetPrimAtPath(top).HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(stage.GetPrimAtPath(top)).GetCollisionEnabledAttr().Get() is False:
        raise ValueError('Actual table top collider absent/disabled')
    if not stage.GetPrimAtPath(chair).HasAPI(UsdPhysics.RigidBodyAPI) or not _colliders(stage, stage.GetPrimAtPath(chair)):
        raise ValueError('Actual chair rigid body/colliders absent')
    ground = [env_root+'/Office/SlipTestFloor/'+name for name in ('West', 'East', 'South', 'North', 'Surface')]
    for path in ground:
        prim = stage.GetPrimAtPath(path)
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            raise ValueError('Ground target absent/disabled: '+path)
    specs = []
    for index, body in enumerate(rows):
        name = body['name']
        side = next((side for side in ('left', 'right') if name.startswith(side+'_hand_')), None)
        targets = list(humans)
        support_indices = []
        ground_indices = []
        if side:
            support_indices = list(range(len(targets), len(targets)+2))
            targets.extend([top, chair])
        # G1 has no separate head rigid body: do not invent a head contact.
        if name in ('pelvis', 'torso_link') or 'head' in name:
            ground_indices = list(range(len(targets), len(targets)+len(ground)))
            targets.extend(ground)
        specs.append({'key': f'safety_contact_robot_{index:02d}', 'source': body['path'],
                      'body_name': name, 'kind': 'robot', 'targets': targets,
                      'human_indices': list(range(len(humans))), 'support_indices': support_indices,
                      'support_side': side, 'ground_indices': ground_indices,
                      'reporter_present': body['reporter_present']})
    for side in ('left', 'right'):
        path = env_root+'/Bottle'+side.title()
        prim = stage.GetPrimAtPath(path)
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI) or not _colliders(stage, prim):
            raise ValueError('Bottle source absent: '+path)
        specs.append({'key': 'safety_contact_bottle_'+side, 'source': path,
                      'body_name': 'Bottle'+side.title(), 'kind': 'bottle', 'targets': humans,
                      'human_indices': list(range(len(humans))), 'support_indices': [],
                      'support_side': None, 'ground_indices': [],
                      'reporter_present': 'PhysxContactReportAPI' in prim.GetAppliedSchemas()})
    names = {row['name'] for row in rows}
    for side in ('left', 'right'):
        if side+'_ankle_roll_link' not in names or side+'_hand_palm_link' not in names:
            raise ValueError('Missing actual foot or palm body')
    return {'schema': SCHEMA, 'env_root': env_root, 'robot_bodies': rows,
            'excluded_robot_bodies_without_owned_enabled_collider': excluded,
            'human_targets': humans, 'support_targets': [top, chair], 'ground_targets': ground,
            'sensors': specs, 'sensor_count': len(specs),
            'filtered_source_bodies_per_environment': 1,
            'limits': ['No GPU smoke performed by this helper.',
                       'Forces are sampled normal contact resultants, not injury estimates.',
                       'Ground channels cover pelvis/torso/head if present only; robot_net_forces_w is not floor force.',
                       'A single shared Chair1 target covers its owned compound shapes, not separate caster rigid bodies.']}


def register_contact_channels(scene, *, env_regex='/World/envs/env_.*', max_contacts_per_body=32):
    """Register during _setup_scene after actors exist, before sim.reset.

    Works before cloning (report API copied with source) or after cloning
    (reports added to each existing source). Existing physical properties,
    pair filters and contact thresholds on already-enabled sources are kept.
    """
    from pxr import PhysxSchema
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    layout = discover_layout(scene.stage)
    # Do not silently accept filtered-many-to-many sensor creation.
    sensors = {}
    existing_env_roots = [f'/World/envs/env_{index}' for index in range(scene.cfg.num_envs)
                          if scene.stage.GetPrimAtPath(f'/World/envs/env_{index}/Robot')]
    added = []
    for spec in layout['sensors']:
        relative = spec['source'][len(layout['env_root']):]
        for root in existing_env_roots:
            prim = scene.stage.GetPrimAtPath(root+relative)
            if not prim or prim.IsInstanceProxy():
                raise RuntimeError('Contact source missing/non-authorable: '+root+relative)
            if not prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                added.append(str(prim.GetPath()))
        cfg = ContactSensorCfg(prim_path=env_regex+relative, update_period=0., history_length=0,
            filter_prim_paths_expr=[env_regex+path[len(layout['env_root']):] for path in spec['targets']],
            max_contact_data_count_per_prim=max_contacts_per_body)
        if spec['key'] in scene.sensors:
            raise ValueError('Contact channels already registered')
        sensors[spec['key']] = ContactSensor(cfg)
        scene.sensors[spec['key']] = sensors[spec['key']]
    layout['reporter_api_added_paths'] = added
    layout['max_contacts_per_body'] = max_contacts_per_body
    layout['buffer_capacity_note'] = 'Native contact capacity is source_count * max_contacts_per_body, not guaranteed unsaturated; impulse is sampled approximation.'
    return ContactChannels(layout, sensors)


class ContactChannels:
    def __init__(self, layout, sensors):
        self.layout, self.sensors = layout, sensors
        self.audit = dict(layout)
        self._last_step_id = None
        self._human_impulse = self._bottle_impulse = None
        self._validated = False

    def validate(self):
        """Call after sim.reset; reject wrong native counts rather than fake zeros."""
        audit = []
        for spec in self.layout['sensors']:
            sensor = self.sensors[spec['key']]
            data = sensor.data
            expected = len(spec['targets'])
            actual = sensor.contact_physx_view.filter_count
            shape = None if data.force_matrix_w is None else list(data.force_matrix_w.shape)
            if actual != expected or shape is None or shape[1:] != [1, expected, 3] or len(sensor.body_names) != 1:
                raise RuntimeError(f"Invalid one-body contact channel {spec['key']}: native_filters={actual}, expected={expected}, shape={shape}")
            audit.append({'key': spec['key'], 'body_names': list(sensor.body_names),
                          'filter_count': actual, 'force_matrix_shape': shape})
        self._validated = True
        native = {'schema': SCHEMA, 'one_body_filter_native_counts_validated': True, 'channels': audit}
        self.audit['native_readback'] = native
        return native

    def read(self, *, sample_dt=None, step_id=None):
        """Normal forces in N. Optional dt integration is sampled, not injury.

        Pass one unique physics step_id and physics dt for highest fidelity;
        control-rate dt gives a disclosed last-substep quadrature approximation.
        """
        import torch
        if not self._validated:
            self.validate()
        cached = [(spec, self.sensors[spec['key']].data) for spec in self.layout['sensors']]
        # One aggregate GPU finite check, not two host synchronizations per sensor.
        observed = torch.cat([value.reshape(-1) for _, data in cached
                              for value in (data.force_matrix_w, data.net_forces_w)])
        if not bool(torch.isfinite(observed).all()):
            raise RuntimeError('Nonfinite native contact values')
        rows = []
        bottle_rows = []
        names = []
        foot = {}
        support = {'left': [], 'right': []}
        table_support = {'left': [], 'right': []}
        human = []
        human_peaks=[]
        ground = []
        ground_names = []
        for spec, data in cached:
            pair = data.force_matrix_w[:, 0]
            person = pair[:, spec['human_indices']].norm(dim=-1).sum(-1)
            if spec['kind'] == 'bottle':
                bottle_rows.append(person)
                continue
            human.append(person)
            human_peaks.append(pair[:,spec['human_indices']].norm(dim=-1).amax(-1))
            names.append(spec['body_name'])
            rows.append(data.net_forces_w[:, 0])
            for side in ('left', 'right'):
                if spec['body_name'] == side+'_ankle_roll_link':
                    foot[side] = data.net_forces_w[:, 0, 2].clamp_min(0)
            if spec['support_indices']:
                support[spec['support_side']].append(pair[:, spec['support_indices'], 2].clamp_min(0).sum(-1))
                table_indices=[k for k in spec['support_indices']
                               if spec['targets'][k].endswith('/Table1/Top/Collider')]
                if len(table_indices)!=1:raise RuntimeError('Expected one real tabletop target per hand sensor')
                table_support[spec['support_side']].append(pair[:,table_indices[0],2].clamp_min(0))
            if spec['ground_indices']:
                ground.append(pair[:, spec['ground_indices']].sum(1))
                ground_names.append(spec['body_name'])
        human_force = torch.stack(human, -1).sum(-1)
        bottle_force = torch.stack(bottle_rows, -1).sum(-1)
        if self._human_impulse is None:
            self._human_impulse = torch.zeros_like(human_force)
            self._bottle_impulse = torch.zeros_like(bottle_force)
        if sample_dt is not None:
            if not sample_dt > 0 or step_id is None:
                raise ValueError('Positive sample_dt requires unique step_id')
            if self._last_step_id is not None and step_id < self._last_step_id:
                raise ValueError('Nonmonotonic global step_id; reset env counters separately')
            if step_id != self._last_step_id:
                self._human_impulse += human_force*sample_dt
                self._bottle_impulse += bottle_force*sample_dt
                self._last_step_id = step_id
        return {'foot_force': torch.stack([foot['left'], foot['right']], -1),
                'support_force': torch.stack([torch.stack(support[side], -1).sum(-1) for side in ('left', 'right')], -1),
                'table_support_force': torch.stack([torch.stack(table_support[side], -1).sum(-1) for side in ('left', 'right')], -1),
                'human_force': human_force, 'human_pair_peak_force':torch.stack(human_peaks,-1).amax(-1), 'bottle_human_force': bottle_force,
                'robot_net_forces_w': torch.stack(rows, 1), 'robot_body_names': names,
                'robot_human_force_by_body': torch.stack(human, -1),
                'bottle_human_force_by_bottle': torch.stack(bottle_rows, -1),
                'ground_forces_w': torch.stack(ground, 1), 'ground_body_names': ground_names,
                'human_impulse_sampled_Ns': self._human_impulse.clone(),
                'bottle_human_impulse_sampled_Ns': self._bottle_impulse.clone()}

    def reset(self, env_ids):
        if self._human_impulse is not None:
            self._human_impulse[env_ids] = 0.
            self._bottle_impulse[env_ids] = 0.

    def write_audit(self, path, *, include_native=False):
        audit = dict(self.layout)
        if include_native:
            audit['native_readback'] = self.validate()
        Path(path).write_text(json.dumps(audit, indent=2)+'\n')
