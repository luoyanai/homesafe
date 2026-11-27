"""HD render-only settings and exact nonphysical boundary visibility override."""
from pathlib import Path
import hashlib
import importlib.util
import json

FROZEN_PACKAGE=Path('/home/ly/saferobot/training/releases/20261117_human_protection_boundary_eval_v5/saferobot/training/safety_recovery')
CAMERA_PATH='/World/RightBottlePreviewCamera'
CAMERA_EYE=(1.50,1.95,2.35)
CAMERA_LOOK=(1.80,-.05,.58)
HD_SETTINGS={
    '/rtx-transient/resourcemanager/enableTextureStreaming':True,
    '/rtx-transient/resourcemanager/texturestreaming/memoryBudget':.25,
    '/rtx-transient/resourcemanager/maxMipCount':13,
    '/rtx/translucency/enabled':True,
    '/rtx/reflections/enabled':True,
    '/rtx/indirectDiffuse/enabled':True,
    '/rtx/ambientOcclusion/enabled':True,
    '/rtx-transient/dlssg/enabled':False,
}


def apply_hd_render_settings():
    import carb
    settings=carb.settings.get_settings()
    for key,value in HD_SETTINGS.items():settings.set(key,value)
    return {key:settings.get(key) for key in HD_SETTINGS}


def configure_hd_render(cfg):
    render=cfg.sim.render
    render.enable_translucency=True;render.enable_reflections=True
    render.enable_global_illumination=True;render.enable_ambient_occlusion=True
    render.enable_direct_lighting=True;render.enable_shadows=True
    render.antialiasing_mode='DLSS';render.dlss_mode=1
    render.enable_dlssg=False;render.samples_per_pixel=4
    render.carb_settings=dict(HD_SETTINGS)
    cfg.viewer.eye=CAMERA_EYE;cfg.viewer.lookat=CAMERA_LOOK
    cfg.viewer.resolution=(1920,1080)


def hide_debug_boundaries(stage):
    from pxr import UsdGeom
    hidden=[]
    for prim in stage.Traverse():
        path=str(prim.GetPath())
        if not any(path.endswith('/Office/SlipTestFloor/Boundary'+str(i)) for i in range(4)):continue
        if not prim.IsA(UsdGeom.Gprim):raise RuntimeError('Expected an exact visual boundary Gprim: '+path)
        cursor=prim
        while cursor and str(cursor.GetPath())!='/':
            if any('Physics' in s or 'Physx' in s for s in cursor.GetAppliedSchemas()):
                raise RuntimeError('Refusing to hide a boundary with a physical API or ancestor: '+path)
            cursor=cursor.GetParent()
        UsdGeom.Imageable(prim).MakeInvisible();hidden.append(path)
    if len(hidden)!=4:raise RuntimeError('Expected exactly four original nonphysical boundary prims')
    return hidden


def full_buffers(raw):
    import torch
    result={k:v.detach().clone() for k,v in vars(raw).items() if isinstance(v,torch.Tensor)}
    for name,obj in [('robot',raw.robot),('chair',raw.chair),('human',raw.dynamics),*raw.bottles.items()]:
        for field in ('root_state_w','joint_pos','joint_vel','joint_pos_target','joint_vel_target','joint_effort_target','object_state_w'):
            if hasattr(obj.data,field):result[name+'.'+field]=getattr(obj.data,field).detach().clone()
    for name in ('stand_hold','settled_balance','recovery_controller','arm_rest'):
        obj=getattr(raw,name,None)
        if obj is not None:
            for k,v in vars(obj).items():
                if isinstance(v,torch.Tensor):result[name+'.'+k]=v.detach().clone()
    return result


def buffer_hashes(buffers):
    return {k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()) for k,v in buffers.items()}


def signature_hash(signature):
    return hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()


spec=importlib.util.spec_from_file_location('native_hd_frozen_visuals',FROZEN_PACKAGE/'evaluation_visuals.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)


class EvaluationVisuals(base.EvaluationVisuals):
    def __init__(self,raw):
        from pxr import UsdGeom
        import sys
        source='/home/ly/saferobot/scene_variants/seated_delivery_v4_continuous'
        if source not in sys.path:sys.path.insert(0,source)
        from visual_room import physics_signature
        signature_before=physics_signature(raw.scene.stage)
        buffers_before=full_buffers(raw)
        super().__init__(raw,camera_eye=CAMERA_EYE,camera_look=CAMERA_LOOK)
        hidden=hide_debug_boundaries(raw.scene.stage)
        signature_after=physics_signature(raw.scene.stage)
        buffers_after=full_buffers(raw)
        before_hashes=buffer_hashes(buffers_before);after_hashes=buffer_hashes(buffers_after)
        if signature_before!=signature_after or before_hashes!=after_hashes:
            raise RuntimeError('HD presentation changed physical signatures or native/control buffers')
        audit=dict(schema='native_hd_visual_isolation.v1',hidden_nonphysical_debug_prims=hidden,
            before_physics_signature_sha256=signature_hash(signature_before),
            after_physics_signature_sha256=signature_hash(signature_after),
            buffers_before=before_hashes,buffers_after=after_hashes,
            physics_signature_equal=True,physical_and_control_buffers_equal=True,
            physics_steps_added=0,body_state_writes=0,collision_materials_or_geometry_edits=0,
            render_settings=HD_SETTINGS,camera_eye=CAMERA_EYE,camera_look=CAMERA_LOOK,
            water_reflection_and_existing_contact_droplets_retained=True)
        self.audit['hd_isolation']=audit
        Path(raw.cfg.output_dir,'hd_visual_isolation_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
