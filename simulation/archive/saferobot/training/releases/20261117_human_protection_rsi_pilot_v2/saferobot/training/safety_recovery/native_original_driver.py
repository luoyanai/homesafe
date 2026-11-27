#!/usr/bin/env python3
"""Existing saved policies + explicit new scene/analytic placement evaluation.

No optimization. No rollout robot/bottle state setters. The first actual
natural attempt remains continuous across the original carry success gate.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys

HERE = Path('/home/ly/saferobot/scene_variants/seated_delivery_v4_continuous')
ROOT = HERE.parents[1]
ENTRY = ROOT/'training/releases/20261112_loaded_walk_v8_upper593_adapt/saferobot/training/preview_right_bottle.py'
ENTRY_SHA = '95bdfc777124973733290cc5acaf45bbebe2c5153fa87731032f6bb2985d112f'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--slip', action='store_true')
    parser.add_argument('--passive_casters', action='store_true')
    parser.add_argument('--fallen_motor_guard', action='store_true')
    parser.add_argument('--collision_integrity', action='store_true')
    parser.add_argument('--late_collision_integrity', action='store_true')
    parser.add_argument('--accurate_torso_collision', action='store_true')
    parser.add_argument('--accurate_sole_collision', action='store_true')
    parser.add_argument('--contact_water_visual', action='store_true')
    parser.add_argument('--local_floor_colliders', action='store_true')
    parser.add_argument('--slip_speed', type=float, default=.30)
    parser.add_argument('--slip_duration', type=float, default=.80)
    parser.add_argument('--slip_yaw_trigger', type=float, default=2.80)
    parser.add_argument('--slip_y_max', type=float, default=-.065)
    parser.add_argument('--slip_direction_y', type=float, choices=(-1., 1.), default=1.)
    # All vertical walls remain visible; only the existing ceiling cutaway is used.
    parser.add_argument('--reaction_tail_seconds', type=float, default=6.)
    parser.add_argument('--person_offset_xy', nargs=2, type=float, default=(0., 0.))
    parser.add_argument('--contact_closeup', action='store_true')
    parser.add_argument('--human_turn', action='store_true')
    parser.add_argument('--render_settle', type=int, default=2)
    parser.add_argument('--place_target', nargs=3, type=float, default=(1.25, .10, .884396))
    options, rest = parser.parse_known_args()
    if sha(ENTRY) != ENTRY_SHA:
        raise RuntimeError('Original immutable preview entry changed')
    sys.path.insert(0, str(ENTRY.parent))
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location('existing_policy_preview', ENTRY)
    preview = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = preview; spec.loader.exec_module(preview)
    original_configs = preview.load_configs
    room = HERE/('office_delivery_slip.usda' if options.slip else 'office_delivery_baseline.usda')

    def configs(args):
        cfg, agent, mapping = original_configs(args)
        if args.num_envs != 1 or args.device != 'cpu':
            raise ValueError('This explicitly modified test is CPU1 only')
        if args.stop_after_episodes != 1:
            raise ValueError('Exactly one continuous attempt requires --stop_after_episodes 1')
        # Full original restore/hash validation precedes this disclosed scene
        # override. It is not a strict original-scene policy evaluation.
        from pxr import Usd, UsdGeom, Gf
        import numpy as np
        human_meta = json.loads((HERE/'human_runtime_metadata.json').read_text())
        frozen_room = args.output_dir/'room_frozen.usdc'
        scene = Usd.Stage.Open(str(room))
        scene = Usd.Stage.Open(scene.Flatten())
        args.floor_partition_audit = None
        if options.local_floor_colliders:
            from floor_contact_partition_v3 import install as install_floor_partition
            args.floor_partition_audit = install_floor_partition(scene)
            (args.output_dir/'floor_partition_audit.json').write_text(json.dumps(args.floor_partition_audit, indent=2)+'\n')
        if options.local_floor_colliders:
            from isaaclab.managers import EventTermCfg
            cfg.scene.replicate_physics = False
            from bottle_floor_contact_v1 import install_before_physics
            cfg.events.bottle_floor_contact_selection = EventTermCfg(func=install_before_physics, mode='prestartup', params={'output_file': str(args.output_dir/'bottle_floor_filter_audit.json')})
        args.passive_casters_audit = None
        if options.passive_casters:
            from chair_casters_v7 import install as install_casters
            args.passive_casters_audit = install_casters(scene)
            from carb.settings import get_settings
            from omni.physx.bindings._physx import SETTING_COLLISION_APPROXIMATE_CYLINDERS
            args.passive_casters_audit['cylinder_approximation_carb_setting'] = get_settings().get(SETTING_COLLISION_APPROXIMATE_CYLINDERS)
            (args.output_dir/'passive_casters_scene_audit.json').write_text(json.dumps(args.passive_casters_audit, indent=2)+'\n')
        dx, dy = options.person_offset_xy
        if abs(dx) > .3 or abs(dy) > .3:
            raise ValueError('Initial furniture reposition exceeds explicit local test scope')
        if dx or dy:
            # Initial scene authoring only, before gym.make / any simulation.
            # Reposition chair and complete person together; no rollout setter.
            shift = np.eye(4); shift[:2, 3] = [dx, dy]
            cache = UsdGeom.XformCache()
            for path in (human_meta['root_path'], human_meta['chair']['path']):
                prim = scene.GetPrimAtPath(path)
                world = np.asarray(cache.GetLocalToWorldTransform(prim)).T
                parent = np.asarray(cache.GetLocalToWorldTransform(prim.GetParent())).T
                local = np.linalg.inv(parent) @ shift @ world
                UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
            human_meta['skin_matrix_world'] = (shift @ np.asarray(human_meta['skin_matrix_world'])).tolist()
            for b in human_meta['bodies'].values():
                b['rest_world_matrix'] = (shift @ np.asarray(b['rest_world_matrix'])).tolist()
            human_meta['chair']['rest_world_matrix'] = (shift @ np.asarray(human_meta['chair']['rest_world_matrix'])).tolist()
            for j in human_meta['joints'].values():
                j['anchor_world'][0] += dx; j['anchor_world'][1] += dy
        human_meta['explicit_initial_scene_translation_xy_m'] = [dx, dy]
        args.reactive_human_metadata = human_meta
        scene.Flatten().Export(str(frozen_room))
        cfg.scene.office.spawn.usd_path = str(frozen_room)
        cfg.episode_length_s = 180.
        # Explicit evaluation-only destination shift, through the original
        # continuous follower and physical motors. No body/state reposition.
        original_route = dict(cfg.right_smooth_route_config)
        shifted_route = dict(original_route)
        anchors = list(shifted_route['anchors'])
        anchors[-2] = (1.83, .31)
        anchors[-1] = (1.68, -.18)
        shifted_route['anchors'] = tuple(anchors)
        cfg.right_smooth_route_config = shifted_route
        args.diagnostic_cfg_diff['approach_to_person'] = {
            'original_route': original_route, 'evaluation_route': shifted_route,
            'scope': 'Closer turn approach: penultimate x1.83, final(1.68,-.18), original follower/motors; no physical state writes'}
        args.contact_integrity_cfg_audit = None
        if options.collision_integrity:
            from contact_integrity_v1 import configure
            args.contact_integrity_cfg_audit = configure(cfg)
        args.torso_collision_audit = None
        if options.accurate_torso_collision:
            from torso_collision_v1 import build as build_torso_collision
            args.torso_collision_audit = build_torso_collision(cfg.scene.robot.spawn.usd_path, args.output_dir/'robot_contact_frozen.usdc')
            cfg.scene.robot.spawn.usd_path = args.torso_collision_audit['evaluation_asset']
            args.diagnostic_cfg_diff['torso_collision_fidelity'] = args.torso_collision_audit
        args.sole_collision_audit = None
        if options.accurate_sole_collision:
            from sole_collision_v2 import build as build_sole_collision
            args.sole_collision_audit = build_sole_collision(cfg.scene.robot.spawn.usd_path, args.output_dir/'robot_sole_frozen.usdc')
            cfg.scene.robot.spawn.usd_path = args.sole_collision_audit['evaluation_asset']
            args.diagnostic_cfg_diff['sole_collision_fidelity'] = args.sole_collision_audit
        from visual_lighting_v3 import configure_render
        configure_render(cfg)
        from isaaclab.sensors import ContactSensorCfg
        from reactive_human_sensors import HumanRobotContactSensor
        if options.passive_casters:
            for i in range(5):
                setattr(cfg.scene, 'caster_contact_'+str(i), ContactSensorCfg(
                    prim_path='{ENV_REGEX_NS}/Office/PassiveChairCasters/Wheel'+str(i),
                    update_period=0., history_length=1, track_pose=True))
        for name, body in human_meta['bodies'].items():
            setattr(cfg.scene, 'human_contact_'+name, ContactSensorCfg(
                class_type=HumanRobotContactSensor,
                prim_path='{ENV_REGEX_NS}'+body['path'], update_period=0., history_length=1,
                track_pose=True, max_contact_data_count_per_prim=128,
                filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/.*']))
        cfg.scene.seated_person_torso_contact = ContactSensorCfg(
            prim_path='{ENV_REGEX_NS}/Robot/torso_link', update_period=0., history_length=1,
            filter_prim_paths_expr=['{ENV_REGEX_NS}'+body['path'] for body in human_meta['bodies'].values()])
        cfg.scene.human_chair_contact = ContactSensorCfg(
            prim_path='{ENV_REGEX_NS}'+human_meta['chair']['path'], update_period=0., history_length=1,
            track_pose=True, filter_prim_paths_expr=['{ENV_REGEX_NS}'+body['path'] for body in human_meta['bodies'].values()])
        args.diagnostic_cfg_diff['seated_delivery_scene'] = {
            'path': str(room), 'sha256': sha(room),
            'composed_frozen_scene': str(frozen_room), 'composed_scene_sha256': sha(frozen_room),
            'original_source_restore_preceded_override': True,
            'scope': 'new evaluation scene with seated person and contact-driven floor test'}
        args.diagnostic_cfg_diff['initial_person_and_chair_translation_xy_m'] = [dx, dy]
        args.diagnostic_cfg_diff['static_floor_partition'] = args.floor_partition_audit
        args.diagnostic_cfg_diff['evaluation_duration_s'] = {'episode_limit': 180., 'single_attempt_capture_limit': 175.}
        for name in ('run_delivery_final41.py', 'placement_controller.py', 'sliding_floor_v5.py', 'manifest.json',
                     'reactive_human.py', 'reactive_human_sensors.py', 'human_runtime_metadata.json', 'reactive_human_metadata.json',
                     'ragdoll_skin_manifest.json', 'ragdoll_skin_data.npz', 'build_reactive_human.py', 'build_scene.py', 'human_turn_v3.py', 'visual_bottles.py', 'visual_lighting_v3.py', 'visual_room.py', 'visual_room_details_v2.py', 'restore_table_material.py', 'cinematic_camera_v2.py', 'chair_casters_v7.py', 'visual_cabinet_water_v1.py', 'visual_cabinet_water_v2.py', 'contact_integrity_v1.py', 'contact_integrity_v2.py', 'fallen_motor_guard_v1.py', 'torso_collision_v1.py', 'sole_collision_v2.py', 'water_contact_v7.py', 'water_contact_v6.py', 'water_contact_v5.py', 'water_contact_v4.py', 'water_contact_v3.py', 'water_contact_v2.py', 'water_contact_v1.py', 'floor_contact_partition_v3.py', 'bottle_floor_contact_v1.py'):
            shutil.copy2(HERE/name, args.output_dir/name)
        (args.output_dir/'human_runtime_metadata.json').write_text(json.dumps(human_meta, indent=2)+'\n')
        return cfg, agent, mapping

    preview.load_configs = configs
    BaseCapture = preview.TraceCapture

    class DeliveryCapture(BaseCapture):
        def __init__(self, raw, args, report, writer=None, font=None):
            super().__init__(raw, args, report, writer, font)
            # Restore the original full-height interior wall behind Storage1.
            # Visibility only: the existing wall geometry/collider/material stays.
            from pxr import UsdGeom, UsdShade
            from visual_room import physics_signature
            stage = raw.scene.stage
            wall_path = '/World/envs/env_0/Office/Room/Architecture/Wall2'
            wall = stage.GetPrimAtPath(wall_path)
            if not wall:
                raise RuntimeError('Original cabinet-back wall is missing')
            physical_before = physics_signature(stage)
            UsdGeom.Imageable(wall).MakeVisible()
            if physical_before != physics_signature(stage):
                raise RuntimeError('Wall visibility restoration changed physics')
            report['interior_back_wall'] = {'path': wall_path,
                'visibility': UsdGeom.Imageable(wall).ComputeVisibility(),
                'geometry_and_collision_unchanged': True,
                'original_physical_prims_verified_unchanged': len(physical_before),
                'purpose': 'Original indoor wall behind the seated person and bookcase; no exterior cutaway'}
            from placement_controller import PlacementController
            from sliding_floor_v5 import FloorPulse
            self.place = PlacementController(raw, options.place_target)
            self.place.install()
            from reactive_human import ReactiveHuman
            self.human = ReactiveHuman(raw, args.reactive_human_metadata,
                                       '/World/envs/env_0/Office/ReactiveHuman/Visual')
            report['human_sensor_readback_audit'] = self.human.sensor_audit
            self.floor = FloorPulse(raw, enabled=options.slip,
                                    speed=options.slip_speed, duration=options.slip_duration,
                                    yaw_trigger=options.slip_yaw_trigger, direction_y=options.slip_direction_y, trigger_y_max=options.slip_y_max)
            from human_turn_v3 import HumanTurn
            self.human_turn = HumanTurn(raw, self.human) if options.human_turn else None
            self.turn_state = {}
            self.report['human_turn_binding_audit'] = self.human_turn.binding_audit if self.human_turn is not None else None
            self.floor_state = {'enabled': options.slip, 'trigger_time_s': None, 'surface_velocity_m_s': [0., 0., 0.]}
            from contact_integrity_v2 import FloorTriggeredContactIntegrity
            self.late_integrity = FloorTriggeredContactIntegrity(raw, enabled=options.late_collision_integrity)
            original_command = raw.right_controller.command
            def command(action):
                if self.human_turn is not None:
                    p = raw.scene['robot'].data.root_pos_w[0]-raw.scene.env_origins[0]
                    self.turn_state = self.human_turn.before_physics(allow_attention=bool(p[0] > 1.55 and p[1] < .55))
                self.floor_state = self.floor.step()
                self.late_integrity.step(self.floor_state)
                return original_command(action)
            raw.right_controller.command = command
            from fallen_motor_guard_v1 import FallenMotorGuard
            self.fall_guard = FallenMotorGuard(raw, enabled=options.fallen_motor_guard).install()
            report['fall_guard_initial'] = self.fall_guard.status()
            report['torso_collision_fidelity'] = args.torso_collision_audit
            report['sole_collision_fidelity'] = args.sole_collision_audit
            report['contact_integrity_cfg'] = args.contact_integrity_cfg_audit
            if options.collision_integrity:
                from contact_integrity_v1 import readback
                report['contact_integrity_readback'] = readback(raw)
            report['robot_body_names'] = list(raw.scene['robot'].body_names)
            robot_view = raw.scene['robot'].root_physx_view
            report['native_robot_contact_offsets'] = robot_view.get_contact_offsets().cpu().tolist()
            report['native_robot_rest_offsets'] = robot_view.get_rest_offsets().cpu().tolist()
            report['native_robot_masses'] = robot_view.get_masses().cpu().tolist()
            report['native_robot_inertias'] = robot_view.get_inertias().cpu().tolist()
            self.carry_time = None
            self.failure_time = None
            self.first_failure = None
            self.finished = False
            self.closeup_start = None
            from cinematic_camera_v2 import CinematicCamera
            self.camera_planner = CinematicCamera()
            self.report['cinematic_camera'] = {'source_sha256': sha(HERE/'cinematic_camera_v2.py'), 'physical_state_writes': False, 'continuous_no_cuts': True, 'frame_source': 'native measured root and chair'}
            self.runtime_reset_events = []
            original_reset = raw._reset_idx
            def guarded_reset(env_ids):
                if len(env_ids):
                    self.runtime_reset_events.append({'step': int(raw.common_step_counter), 'env_ids': env_ids.detach().cpu().tolist()})
                    raise RuntimeError('Continuous capture forbids any reset after initial scene creation')
                return original_reset(env_ids)
            raw._reset_idx = guarded_reset
            from pxr import UsdGeom
            for i in range(4):
                prim = raw.scene.stage.GetPrimAtPath('/World/envs/env_0/Office/SlipTestFloor/Boundary'+str(i))
                if prim: UsdGeom.Imageable(prim).MakeInvisible()
            before_visual = preview.physical_buffers(raw)
            human_before_visual = self.human.physical_snapshot()
            from visual_bottles import install_visual_bottles
            from visual_lighting_v3 import install_lighting
            from visual_room import install_visual_room
            from visual_room_details_v2 import install_extra_details
            from restore_table_material import restore_table_material
            self.report['visual_bottles'] = install_visual_bottles(raw)
            self.report['visual_room'] = install_visual_room(raw)
            self.report['visual_room_extra_details'] = install_extra_details(raw)
            self.report['table_original_material'] = restore_table_material(raw)
            from visual_cabinet_water_v2 import install_visual_cabinet_water
            self.report['visual_cabinet_water'] = install_visual_cabinet_water(raw, puddle_center_xy=(1.90, -.06))
            self.water_contact_visual = None
            if options.contact_water_visual:
                from water_contact_v7 import WaterContactVisual
                self.water_contact_visual = WaterContactVisual(raw,self.report['visual_cabinet_water'])
                self.report['water_contact_visual'] = self.water_contact_visual.status()

            self.report['passive_casters'] = args.passive_casters_audit
            self.caster_fork_views={}
            if options.passive_casters:
                for i in range(5):
                    self.caster_fork_views[str(i)] = raw.scene['caster_contact_'+str(i)]._physics_sim_view.create_rigid_body_view('/World/envs/env_0/Office/PassiveChairCasters/Fork'+str(i))
                self.report['caster_native_initial_properties'] = {str(i): {'mass':raw.scene['caster_contact_'+str(i)].body_physx_view.get_masses().cpu().tolist(), 'inertias':raw.scene['caster_contact_'+str(i)].body_physx_view.get_inertias().cpu().tolist()} for i in range(5)}
            self.report['visual_lighting_v3'] = install_lighting(raw)
            preview.assert_render_unchanged(raw, before_visual)
            self.human.assert_visual_did_not_move_physics(human_before_visual)
            (args.output_dir/'visual_install_audit.json').write_text(json.dumps({'bottles': self.report['visual_bottles'], 'lighting': self.report['visual_lighting_v3'], 'room': self.report['visual_room'], 'extra_details': self.report['visual_room_extra_details'], 'original_table': self.report['table_original_material'], 'cabinet_water': self.report['visual_cabinet_water']}, indent=2)+'\n')
            shutil.copytree(HERE/'visual_assets', args.output_dir/'visual_assets')
            shutil.copytree(HERE/'visual_room_assets', args.output_dir/'visual_room_assets')
            shutil.copytree(HERE/'visual_room_detail_assets_v2', args.output_dir/'visual_room_detail_assets_v2')
            shutil.copytree(HERE/'lighting_assets', args.output_dir/'lighting_assets')
            shutil.copytree(HERE/'restore_table_assets', args.output_dir/'restore_table_assets')
            self.initialized = False
            import torch
            init = {'scope': 'read-only native state after original natural reset and before first action; no restore', 'root_world13': raw.scene['robot'].data.root_state_w.detach().cpu().tolist(), 'q': raw.scene['robot'].root_physx_view.get_dof_positions().detach().cpu().tolist(), 'qd': raw.scene['robot'].root_physx_view.get_dof_velocities().detach().cpu().tolist(), 'bottles': {n: raw.scene[n].data.root_state_w.detach().cpu().tolist() for n in ('bottle_right','bottle_left')}, 'checkpoint_sha256': sha(args.checkpoint), 'scene_sha256': sha(args.output_dir/'room_frozen.usdc'), 'runtime_reset_count': 0}
            (args.output_dir/'initial_before_action.json').write_text(json.dumps(init, indent=2)+'\n')
            self.report['native_clean_render'] = {'no_text_or_panel': True, 'no_overlay': True, 'RGB_resolution': [args.width, args.height], 'render_settle_passes': options.render_settle, 'hidden_debug_floor_boundary': True}
            self.report.update(
                scope='Existing trained grasp/walk weights + new analytic placement in new seated-person scene',
                unmodified_checkpoint_evaluation=False, learning_enabled=False,
                training_stopped=True, place_evaluated=True, place_is_trained_policy=False,
                scene_override={'path': str(room), 'sha256': sha(room)},
                stress_test=options.slip, slip_speed_m_s=options.slip_speed,
                slip_duration_s=options.slip_duration,
                automatic_stage_reset=False, runtime_reset_count=0,
                human_physics='Free dynamic jointed human with bounded joint drives, real gravity and chair/ground/robot contact',
                human_visual='Original textured skin follows measured PhysX rigid bodies; no impact pose replay',
                human_expression='Bounded contact-triggered jaw opening is visual only; no pain or injury inference',
                termination_semantics='Original carry success becomes intermediate event. Actual original failure terms recorded; controlled lowering while truly grasped/upright and intentional table-supported release use the new placement contact-loss gate instead of old carry lift>=8cm predicate. Single attempt ends explicitly without resetting physical state.')

            if writer is not None:
                from tracking_visualization.video import native_rgb
                before = preview.physical_buffers(raw)
                human_before = self.human.physical_snapshot()
                self.human.after_physics(); self.human.update_visual_skin()
                for _ in range(96): raw.sim.render()
                native_rgb(raw, settle_renders=4)
                preview.assert_render_unchanged(raw, before)
                self.human.assert_visual_did_not_move_physics(human_before)
                self.report['pre_capture_render_warmup'] = {'render_passes': 100, 'physics_unchanged': True, 'purpose': 'Resolve textures and lighting before first saved frame'}

        def capture(self):
            import torch
            self.original()
            raw = self.raw
            t = float(raw.common_step_counter*raw.step_dt)
            fired = {name: raw.termination_manager.get_term(name).clone() for name in self.counts}
            if self.carry_time is None and bool(fired.get('success', torch.tensor([False]))[0]):
                self.carry_time = t
                self.place.start()
            self.place.after_physics()
            human = self.human.after_physics()
            place = self.place.status()
            failures = [name for name, value in fired.items() if bool(value[0]) and name != 'success']
            if (place.get('release_started', False) or place.get('intentional_support_transfer', False)
                    or (place.get('stage') != 'carry' and place.get('grasped', False)
                        and place.get('bottle_up_cos', 0.) > .95)):
                failures = [name for name in failures if name != 'payload_lost']
            if place.get('failed', False):
                failures.append('placement:'+str(place.get('failure_reason')))
            if failures and self.failure_time is None:
                self.failure_time, self.first_failure = t, failures
            clean = bool(place.get('success', False)) and self.failure_time is None
            # Preserve two seconds of true physical response to an adverse
            # floor event, including a fall; never overwrite poses to show it.
            end = clean or (self.failure_time is not None and t >= self.failure_time+options.reaction_tail_seconds) or t >= 175.
            terminal = torch.tensor([end], device=raw.device)
            record = self.measure(terminal, fired)
            record['clean_task_success'] = torch.tensor([clean])
            record['delivery'] = {'carry_success_time_s': self.carry_time, 'placement': place,
                'floor': dict(self.floor_state), 'first_physical_failure_time_s': self.failure_time,
                'first_physical_failure_terms': self.first_failure, 'new_delivery_success': clean,
                'time_limit_censored': bool(t >= 175. and not clean and self.failure_time is None)}
            record['human_response'] = human
            if options.passive_casters:
                record['passive_caster_readback'] = {}
                for i in range(5):
                    sensor=raw.scene['caster_contact_'+str(i)];d=sensor.data
                    record['passive_caster_readback'][str(i)] = {'position_w_m': d.pos_w[0,0], 'quaternion_wxyz': d.quat_w[0,0], 'velocity_linear_angular': sensor.body_physx_view.get_velocities()[0], 'net_normal_force_w_N': d.net_forces_w[0,0], 'fork_pose_xyzw':self.caster_fork_views[str(i)].get_transforms()[0], 'fork_velocity':self.caster_fork_views[str(i)].get_velocities()[0]} 
            record['human_turn'] = self.turn_state
            record['late_collision_integrity'] = self.late_integrity.status()
            self.report['late_collision_integrity'] = self.late_integrity.status()
            guard = self.fall_guard.status()
            record['fallen_motor_guard'] = {k:v for k,v in guard.items() if k not in ('original_motor_parameters','trigger','joint_names','finger_joint_names')}
            record['robot_body_state_world'] = raw.scene['robot'].data.body_state_w[0]
            self.report['fall_guard_final'] = guard
            record['runtime_reset_events'] = list(self.runtime_reset_events)
            if not self.initialized:
                initial = preview.json_values(record)
                initial['support_sensor_filter_paths'] = list(raw.scene['bottle_right_support'].cfg.filter_prim_paths_expr)
                initial['runtime_reset_count'] = len(self.runtime_reset_events)
                initial['source'] = 'first actual physics step after original natural reset; before first grasp'
                (self.args.output_dir/'initial_state.json').write_text(json.dumps(initial, indent=2)+'\n')
                self.initialized = True
            record['timing'] = 'post_physics_continuous_no_automatic_reset'
            self.last = preview.json_values(record)
            self.last['cinematic_camera'] = self.camera_planner.sample(self.last)
            if self.water_contact_visual is not None:
                before_water = preview.physical_buffers(raw)
                human_before_water = self.human.physical_snapshot()
                self.last['water_contact_visual'] = self.water_contact_visual.step(self.last)
                preview.assert_render_unchanged(raw,before_water)
                self.human.assert_visual_did_not_move_physics(human_before_water)
                self.report['water_contact_visual'] = self.water_contact_visual.status()

            self.trace.write(json.dumps(self.last, allow_nan=False)+'\n')
            tick = int(raw.common_step_counter)
            if self.writer is not None and ((tick-1) % self.args.capture_stride == 0 or end):
                self.frame(self.last)
            if tick % self.args.progress_interval == 0 or end:
                self.trace.flush()
                print('SEATED_DELIVERY', json.dumps({'step': tick, 't': t, 'carry_success': self.carry_time,
                    'place': place, 'floor': self.floor_state, 'first_failure': self.first_failure}), flush=True)
            if end and not self.finished:
                self.finished = True
                self.completed[0] += 1; self.successes[0] += int(clean)
                for name in self.first_failure or []:
                    self.counts[name] = self.counts.get(name, 0)+1
                self.counts['success'] = int(clean)
                self.report['delivery_result'] = self.last['delivery']
            # Task continuation changes only termination bookkeeping. No scene
            # reset, no root/joint/bottle state write and no synthetic success.
            raw.termination_manager._terminated_buf[:] = False
            raw.termination_manager._truncated_buf[:] = False
            return torch.zeros_like(terminal)

        def frame(self, record):
            import numpy as np
            from PIL import Image
            from tracking_visualization.video import native_rgb
            before = preview.physical_buffers(self.raw)
            human_before = self.human.physical_snapshot()
            if options.contact_closeup:
                from pxr import Gf, UsdGeom
                c = record['cinematic_camera']
                cam = UsdGeom.Camera.Get(self.raw.scene.stage, '/World/RightBottlePreviewCamera')
                cam.GetFocalLengthAttr().Set(c['focal_length_mm'])
                UsdGeom.Xformable(cam.GetPrim()).MakeMatrixXform().Set(
                    Gf.Matrix4d().SetLookAt(Gf.Vec3d(*c['eye']), Gf.Vec3d(*c['look']), Gf.Vec3d(0.,0.,1.)).GetInverse())
            self.human.update_visual_skin()
            # Final recording uses one validated opaque wet surface and rubber material.
            rgb = native_rgb(self.raw, settle_renders=options.render_settle); preview.assert_render_unchanged(self.raw, before)
            self.human.assert_visual_did_not_move_physics(human_before)
            if rgb.shape != (self.args.height, self.args.width, 3):
                raise RuntimeError('Native clean frame dimensions mismatch')
            self.writer.append_data(rgb)
            if self.frames == 0: Image.fromarray(rgb).save(self.args.output_dir/'first_frame.png')
            if self.frames % 50 == 0 or record['done'][0]: Image.fromarray(rgb).save(self.args.output_dir/'latest_frame.png')
            if record['human_response']['sampled_robot_normal_force_N'] > 5.:
                Image.fromarray(rgb).save(self.args.output_dir/('contact_frame_%05d.png' % self.frames))
            self.timeline.write(json.dumps({'video_frame': self.frames,
                'video_seconds': self.frames/self.report['video_fps'], 'control_step': record['step'],
                'simulated_seconds': record['simulated_seconds'], 'episode': 0,
                'terminal': record['done'][0], 'delivery_success': record['clean_task_success'][0]})+'\n')
            self.timeline.flush(); self.frames += 1

    preview.TraceCapture = DeliveryCapture
    # Sole added execution hook; native_live_hook owns post-step handoff.
    from safety_recovery import native_live_hook
    native_live_hook.install(preview, DeliveryCapture)
    sys.argv = [str(ENTRY)]+rest
    preview.main()


if __name__ == '__main__':
    main()
