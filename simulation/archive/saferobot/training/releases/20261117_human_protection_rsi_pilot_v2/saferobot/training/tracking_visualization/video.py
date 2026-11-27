"""Native Isaac RGB frames plus explicit reference/physical-policy labels."""
from pathlib import Path
import numpy as np


def physics_snapshot(raw):
    """Pull actual PhysX buffers, not only Isaac's lazy/cached state tensors."""
    robot=raw.scene['robot']
    return {'tick':int(raw.common_step_counter),
        'root':robot.root_physx_view.get_root_transforms().clone(),
        'q':robot.root_physx_view.get_dof_positions().clone(),
        'left_bottle':raw.scene['bottle_left'].root_physx_view.get_transforms().clone(),
        'right_bottle':raw.scene['bottle_right'].root_physx_view.get_transforms().clone()}


def assert_physics_unchanged(raw,before):
    import torch
    after=physics_snapshot(raw)
    if before['tick']!=after['tick'] or any(not torch.equal(before[key],after[key]) for key in ('root','q','left_bottle','right_bottle')):
        raise RuntimeError('Native rendering changed actual PhysX root/q/bottle state')


def native_rgb(raw,settle_renders=3,allow_black=False):
    # This Lab version render(recompute=True) reads the annotator without a
    # rendering update. Attach it first, then explicitly render enough frames
    # for visibility changes and first-frame RGB warmup to reach Hydra.
    if not hasattr(raw,'_rgb_annotator'):raw.render(recompute=True)
    for _ in range(settle_renders):raw.sim.render()
    value=np.asarray(raw.render(recompute=True)).copy()
    for _ in range(4):
        if value.size and value.any():break
        raw.sim.render();value=np.asarray(raw.render(recompute=True)).copy()
    if value.ndim!=3 or value.shape[-1]<3 or (not value.any() and not allow_black):
        raise RuntimeError('Native RGB annotator remained empty/black after explicit warmup')
    return value[...,:3].astype(np.uint8)


class RenderCutaway:
    """Ceiling visibility only; colliders, furniture and actual state remain."""
    def __init__(self,raw,enabled=True):
        from pxr import UsdGeom
        self.UsdGeom=UsdGeom;self.saved=[]
        prefix=raw.scene.env_prim_paths[0]+'/Office/Room/Architecture/'
        for relative in ('Ceiling','Luminaire0/Visual','Luminaire1/Visual'):
            prim=raw.scene.stage.GetPrimAtPath(prefix+relative)
            if enabled and prim.IsValid():
                image=UsdGeom.Imageable(prim);self.saved.append((image,image.GetVisibilityAttr().Get()))
                image.MakeInvisible()
        self.metadata={'enabled':bool(self.saved),'hidden_visual_prims':[str(i.GetPath()) for i,_ in self.saved],
            'effect':'Ceiling and suspended-luminaire visual meshes only; no light, furniture, collision or asset state modification'}

    def close(self):
        for image,value in self.saved:image.GetVisibilityAttr().Set(value or 'inherited')




class ActualVideo:
    """Actual-only native render process. No reference ghost is ever created."""
    def __init__(self,raw,output,fps):
        import imageio.v2 as imageio
        self.raw=raw;self.output=Path(output);self.frames=0
        self.writers={'actual_isaac':imageio.get_writer(str(self.output/'actual_isaac.mp4'),
            fps=fps,codec='libx264',quality=8,macro_block_size=1)}
        self.assert_no_ghost()

    def assert_no_ghost(self):
        if self.raw.scene.stage.GetPrimAtPath('/World/TrackingReferenceGhost').IsValid():
            raise RuntimeError('A ghost exists in the actual-policy renderer; refuse contaminated evidence')

    def capture(self,record):
        from PIL import Image
        self.assert_no_ghost();before=physics_snapshot(self.raw)
        rgb=native_rgb(self.raw);assert_physics_unchanged(self.raw,before)
        self.assert_no_ghost()
        self.writers['actual_isaac'].append_data(rgb)
        if not self.frames:Image.fromarray(rgb).save(self.output/'actual_first_frame.png')
        self.frames+=1

    def close(self):
        for writer in self.writers.values():writer.close()


def compose_comparison_frame(reference_rgb,actual_rgb,record):
    """Offline labels/hstack only; neither renderer runs in this process."""
    from PIL import Image,ImageDraw,ImageFont
    reference=record['reference'];actual=record['actual']
    if reference_rgb.shape!=actual_rgb.shape:raise ValueError('Reference/actual RGB dimensions differ')
    h,w=actual_rgb.shape[:2];panel=Image.new('RGB',(w*2,h+128),(14,20,29))
    panel.paste(Image.fromarray(reference_rgb),(0,128));panel.paste(Image.fromarray(actual_rgb),(w,128))
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font=ImageFont.truetype(font if Path(font).exists() else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    draw=ImageDraw.Draw(panel)
    draw.text((16,6),'运动参考 / KINEMATIC REFERENCE',font=font,fill=(65,210,255))
    draw.text((16,34),f"frame {reference['frame_index']}   ref {reference['reference_time_s']:.2f}s   phase {reference['phase']}",font=font,fill='white')
    root=np.asarray(reference['root_state_w'])
    draw.text((16,62),f"Reference base speed {np.linalg.norm(root[7:9]):.2f}m/s   yaw {root[12]:.2f}rad/s",font=font,fill=(175,192,208))
    mode='移动目标 / WALK' if int(reference['phase'])==3 else '操控站稳目标 / STAND'
    draw.text((16,90),mode+'   Visual only, no physics',font=font,fill=(175,192,208))
    draw.text((w+16,6),'真实物理策略 / PHYSICAL POLICY',font=font,fill=(110,235,165))
    draw.text((w+16,34),f"Actual speed {actual['base_speed_m_s']:.2f}m/s   yaw {actual['yaw_rate_rad_s']:.2f}rad/s",font=font,fill='white')
    draw.text((w+16,62),f"t {record['time_s']:.2f}s   actual phase {actual['phase']}   ref phase {reference['phase']}   success {int(actual['clean_task_success'])}",font=font,fill='white')
    mode=actual.get('reference_motion_mode','stand_for_manipulation')
    hold=float(actual.get('motion_state_diagnostics',{}).get('standing_seconds',0.))
    required=float(actual.get('required_arrival_stationary_hold_s',.5))
    origin='natural' if actual['natural_initialization_confirmed'] else 'reference/unconfirmed'
    draw.text((w+16,90),f"target {'WALK' if mode=='walk' else 'STAND'}   arrival hold {hold:.2f}/{required:.2f}s   real contacts   {origin}",font=font,fill=(175,192,208))
    return np.asarray(panel)


class ReferencePreviewVideo:
    """Whole-clip visual-only preview; no actor or physics step is executed."""
    def __init__(self,raw,ghost,path,fps):
        import imageio.v2 as imageio
        from pxr import UsdGeom
        from PIL import ImageFont
        self.raw,self.ghost,self.UsdGeom=raw,ghost,UsdGeom;self.frames=0
        prefix=raw.scene.env_prim_paths[0]
        self.actual=[raw.scene.stage.GetPrimAtPath(prefix+'/'+name) for name in ('Robot','BottleLeft','BottleRight')]
        if not all(p.IsValid() for p in self.actual):raise ValueError('Actual visual roots missing')
        self.visibility=[UsdGeom.Imageable(p).GetVisibilityAttr().Get() for p in self.actual]
        for prim in self.actual:UsdGeom.Imageable(prim).MakeInvisible()
        font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
        self.font=ImageFont.truetype(font if Path(font).exists() else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
        self.path=Path(path)
        self.writer=imageio.get_writer(str(path),fps=fps,codec='libx264',quality=8,macro_block_size=1)

    def capture(self,reference):
        from PIL import Image,ImageDraw
        before=physics_snapshot(self.raw);self.ghost.update(reference);self.ghost.visible(True)
        rgb=native_rgb(self.raw);assert_physics_unchanged(self.raw,before)
        h,w=rgb.shape[:2];panel=Image.new('RGB',(w,h+128),(14,20,29));panel.paste(Image.fromarray(rgb),(0,128))
        draw=ImageDraw.Draw(panel)
        draw.text((16,6),'纯运动参考 / KINEMATIC REFERENCE',font=self.font,fill=(65,210,255))
        draw.text((16,34),'未通过物理策略验证 / NOT PHYSICS VALIDATED',font=self.font,fill=(255,207,94))
        draw.text((16,62),f"frame {reference['frame_index']}   t {reference['reference_time_s']:.2f}s   phase {reference['phase']}   Visual ghost only",font=self.font,fill='white')
        root=np.asarray(reference['root_state_w']);speed=float(np.linalg.norm(root[7:9]))
        mode='移动目标 / WALK' if int(reference['phase'])==3 else '操控站稳目标 / STAND'
        draw.text((16,90),f"{mode}   reference base {speed:.2f}m/s   yaw {root[12]:.2f}rad/s",font=self.font,fill=(175,192,208))
        if not self.frames:panel.save(self.path.with_suffix('.png'))
        self.writer.append_data(np.asarray(panel));self.frames+=1

    def close(self):
        self.writer.close();self.ghost.visible(False)
        for prim,value in zip(self.actual,self.visibility):self.UsdGeom.Imageable(prim).GetVisibilityAttr().Set(value or 'inherited')


class AlignedReferenceVideo(ReferencePreviewVideo):
    """Reference-only process; physical visual roots stay hidden for all frames."""
    def capture(self,reference):
        from PIL import Image
        before=physics_snapshot(self.raw);self.ghost.update(reference);self.ghost.visible(True)
        rgb=native_rgb(self.raw);assert_physics_unchanged(self.raw,before)
        if not self.frames:Image.fromarray(rgb).save(self.path.with_name('reference_first_frame.png'))
        self.writer.append_data(rgb);self.frames+=1
