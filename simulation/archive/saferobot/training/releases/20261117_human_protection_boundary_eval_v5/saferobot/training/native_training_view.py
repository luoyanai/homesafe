"""Render-only native viewport for the environment being optimized by PPO."""
import os
import time
from contextlib import contextmanager


@contextmanager
def hide_clones_before_stage_attachment(num_envs):
    """Author visibility before the full training stage reaches the GUI."""
    import isaaclab.envs.manager_based_env as manager_env
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import Sdf, UsdGeom

    original_attach = manager_env.attach_stage_to_usd_context
    original_scene = manager_env.InteractiveScene
    metadata = {"prehide_count": 0, "stage_attachment_calls": 0,
                "simulated_num_envs": num_envs}
    parent_visibility = None
    parent_previous = None
    parent_previously_authored = False

    def restore_parent_visibility():
        if parent_visibility is not None:
            if parent_previously_authored:
                parent_visibility.Set(parent_previous)
            else:
                parent_visibility.Clear()
            metadata["parent_visibility_restored"] = True

    def create_hidden_scene(cfg):
        nonlocal parent_visibility, parent_previous, parent_previously_authored
        stage = get_current_stage()
        # Match GridCloner.define_base_env's Scope type; Define preserves attrs.
        parent = UsdGeom.Scope.Define(stage, "/World/envs")
        parent_visibility = parent.GetVisibilityAttr()
        parent_previous = parent_visibility.Get()
        parent_previously_authored = parent_visibility.HasAuthoredValueOpinion()
        parent.MakeInvisible()
        metadata["parent_hidden_during_scene_creation"] = True
        started = time.monotonic()
        print("NATIVE_VIEW scene_creation_begin parent_hidden=True", flush=True)
        scene = original_scene(cfg)
        metadata["scene_creation_seconds"] = time.monotonic() - started
        print("NATIVE_VIEW scene_creation_end", metadata["scene_creation_seconds"], flush=True)
        return scene

    def attach_with_hidden_clones(*args, **kwargs):
        stage = get_current_stage()
        prims = [stage.GetPrimAtPath(f"/World/envs/env_{index}") for index in range(1, num_envs)]
        if any(not prim.IsValid() for prim in prims):
            raise RuntimeError("Native preattachment view could not find all physical environment roots")
        images = [UsdGeom.Imageable(prim) for prim in prims]
        with Sdf.ChangeBlock():
            for image in images:
                image.MakeInvisible()
            restore_parent_visibility()
        metadata.update(prehide_count=len(images),
                        stage_attachment_calls=metadata["stage_attachment_calls"] + 1)
        started = time.monotonic()
        print("NATIVE_VIEW stage_attachment_begin hidden_clones", len(images), flush=True)
        result = original_attach(*args, **kwargs)
        metadata["stage_attachment_seconds"] = time.monotonic() - started
        print("NATIVE_VIEW stage_attachment_end", metadata["stage_attachment_seconds"], flush=True)
        return result

    manager_env.attach_stage_to_usd_context = attach_with_hidden_clones
    manager_env.InteractiveScene = create_hidden_scene
    try:
        yield metadata
    finally:
        manager_env.attach_stage_to_usd_context = original_attach
        manager_env.InteractiveScene = original_scene
        if not metadata.get("parent_visibility_restored"):
            restore_parent_visibility()


def _physics_snapshot(raw):
    return {
        "tick": raw.common_step_counter,
        "root": raw.scene["robot"].root_physx_view.get_root_transforms().clone(),
        "q": raw.scene["robot"].root_physx_view.get_dof_positions().clone(),
        **{name: raw.scene[name].root_physx_view.get_transforms().clone()
           for name in ("bottle_left", "bottle_right")},
    }


def suspend_native_training_view():
    """Avoid drawing all clones while the native training scene is built."""
    from omni.kit.viewport.utility import get_active_viewport

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("Isaac GUI has no native viewport before scene creation")
    previous = viewport.updates_enabled
    viewport.updates_enabled = False
    return viewport, previous


def configure_native_training_view(raw, suspended_viewport):
    import torch
    from pxr import UsdGeom
    from omni.kit.viewport.utility import get_active_viewport_and_window

    if not raw.sim.has_gui() or raw.viewport_camera_controller is None:
        raise RuntimeError("Native training view requires the local Isaac GUI")
    before = _physics_snapshot(raw)
    hidden = []
    # USD visibility affects Hydra rendering only, never PhysX actors/colliders.
    for path in raw.scene.env_prim_paths[1:]:
        UsdGeom.Imageable(raw.scene.stage.GetPrimAtPath(path)).MakeInvisible()
    prefix = raw.scene.env_prim_paths[0] + "/Office/Room/Architecture/"
    for relative in ("Ceiling", "Luminaire0/Visual", "Luminaire1/Visual"):
        prim = raw.scene.stage.GetPrimAtPath(prefix + relative)
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(str(prim.GetPath()))
    camera = raw.viewport_camera_controller
    camera.set_view_env_index(0)
    camera.update_view_to_env()
    eye, lookat = (.55, .70, 1.65), (.1, -.02, .9)
    camera.update_view_location(eye=eye, lookat=lookat)
    viewport, window = get_active_viewport_and_window()
    if viewport is None or window is None:
        raise RuntimeError("Isaac GUI has no native viewport window")
    after = _physics_snapshot(raw)
    if before["tick"] != after["tick"] or any(
            not torch.equal(before[key], after[key]) for key in before if key != "tick"):
        raise RuntimeError("Native viewport configuration changed physical state")
    bootstrap_viewport, previous_updates_enabled = suspended_viewport
    bootstrap_viewport.updates_enabled = previous_updates_enabled
    return {
        "enabled": True, "mode": "actual_ppo_training", "display": os.environ.get("DISPLAY"),
        "window": window.title, "visible_env_index": 0, "simulated_num_envs": raw.num_envs,
        "camera": {"origin_type": "env", "eye": eye, "lookat": lookat},
        "render_only_overrides": {"hidden_clone_count": len(raw.scene.env_prim_paths) - 1,
                                  "hidden_env0_visual_prims": hidden},
        "physics_state_unchanged": True,
        "bootstrap_viewport_updates": {"previous": previous_updates_enabled,
                                       "during_scene_creation": False,
                                       "restored": bootstrap_viewport.updates_enabled},
    }


def capture_after_first_training_step(env, path, metadata, publish):
    """Schedule one native screenshot after PPO's first real environment step."""
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

    original_step = env.step

    def first_step(actions):
        result = original_step(actions)
        env.step = original_step
        # Keep the capture task alive until the next normal GUI rendering update.
        env._native_training_capture = capture_viewport_to_file(get_active_viewport(), str(path))
        metadata.update(first_frame=str(path), first_frame_status="capture_scheduled",
                        first_frame_training_step=int(env.unwrapped.common_step_counter))
        publish()
        return result

    env.step = first_step
