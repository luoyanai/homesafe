"""Render-only indoor lighting; no physical or policy state changes."""
from pathlib import Path
import hashlib


def configure_render(cfg):
    render = cfg.sim.render
    render.enable_translucency = True
    render.enable_reflections = True
    render.enable_global_illumination = True
    render.enable_direct_lighting = True
    render.enable_shadows = True
    render.enable_ambient_occlusion = True
    render.antialiasing_mode = 'DLAA'
    render.enable_dlssg = False  # Every delivered video frame is actually rendered.
    render.samples_per_pixel = 4
    render.carb_settings = {'/rtx/translucency/maxRefractionBounces': 12}


def install_lighting(raw):
    from pxr import UsdLux, UsdGeom, Gf
    import carb
    stage = raw.scene.stage
    dome = UsdLux.DomeLight.Get(stage, '/World/light')
    if not dome:
        raise RuntimeError('Expected the original room dome light')
    old = dome.GetIntensityAttr().Get()
    dome.GetIntensityAttr().Set(1000.)
    dome.GetColorAttr().Set(Gf.Vec3f(1.))
    from pxr import Sdf
    hdri = Path(__file__).resolve().parent/'lighting_assets/urban_courtyard_02_2k.hdr'
    if not hdri.is_file(): raise FileNotFoundError(hdri)
    dome.CreateTextureFileAttr(Sdf.AssetPath(str(hdri)))
    dome.CreateTextureFormatAttr('latlong')
    lights = []
    # Broad windows and original ceiling-panel locations. Their only role is
    # illumination; these prims have no geometry collider or rigid-body API.
    specs = [
        ('WindowA', (.44, -2.44, 1.48), (90., 0., 0.), 1.02, 1.85, 850., (.90, .95, 1.)),
        ('WindowB', (2.25, -2.47, 1.48), (90., 0., 0.), .98, 1.85, 850., (.90, .95, 1.)),
        ('CeilingA', (1.325, .505, 2.60), (0., 0., 0.), .80, .80, 1000., (1., .96, .89)),
        ('CeilingB', (1.565, -1.445, 2.60), (0., 0., 0.), .80, .80, 1000., (1., .96, .89)),
    ]
    for name, xyz, rotation, width, height, intensity, color in specs:
        path = '/World/PresentationLights/'+name
        light = UsdLux.RectLight.Define(stage, path)
        light.CreateWidthAttr(width); light.CreateHeightAttr(height)
        light.CreateIntensityAttr(intensity); light.CreateNormalizeAttr(False)
        light.CreateColorAttr(Gf.Vec3f(*color))
        xf = UsdGeom.Xformable(light.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
        lights.append({'path': path, 'position': xyz, 'rotation_xyz_deg': rotation,
                       'width_m': width, 'height_m': height, 'intensity': intensity, 'color': color})
    settings = carb.settings.get_settings()
    settings.set('/rtx/translucency/enabled', True)
    settings.set('/rtx/translucency/maxRefractionBounces', 12)
    settings.set('/rtx-transient/dlssg/enabled', False)
    return {'schema': 'native_interior_lighting_v1', 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'original_dome_intensity': old, 'dome_intensity': 1000., 'lights': lights,
            'physical_state_or_material_changes': False, 'generated_intermediate_video_frames': False,
            'hdri': str(hdri), 'hdri_sha256': hashlib.sha256(hdri.read_bytes()).hexdigest(),
            'actual_refraction_bounces': settings.get('/rtx/translucency/maxRefractionBounces')}
