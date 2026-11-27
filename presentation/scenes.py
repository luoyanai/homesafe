import bisect,csv,json,math,subprocess
from pathlib import Path
from PIL import Image,ImageChops,ImageDraw,ImageEnhance,ImageFilter
import core
ROOT=Path(__file__).resolve().parents[1]
W,H,FPS=1920,1080,25
CFG=json.loads((ROOT/'configs/render_film.json').read_text())
def resolve(v):
 if isinstance(v,dict):return {k:resolve(x) for k,x in v.items()}
 if isinstance(v,list):return [resolve(x) for x in v]
 if isinstance(v,str) and (ROOT/'presentation/assets'/v).is_file():return str(ROOT/'presentation/assets'/v)
 return v
def configure(assets_dir):
 global CFG
 assets=Path(assets_dir).resolve()
 def local(v):
  if isinstance(v,dict):return {k:local(x) for k,x in v.items()}
  if isinstance(v,list):return [local(x) for x in v]
  if isinstance(v,str) and (assets/v).is_file():return str(assets/v)
  return v
 CFG=local(json.loads((ROOT/'configs/render_film.json').read_text()))
configure(ROOT/'presentation/assets')
text=core.text;ease=core.ease
def native_grade(image):return ImageEnhance.Brightness(image).enhance(float(CFG.get('native_brightness',1.08)))

def title(image,line,kicker='',alpha=1):
    lay=core.scene_layer(line,kicker,'');lay.putalpha(lay.getchannel('A').point(lambda v:round(v*alpha)))
    return Image.alpha_composite(image.convert('RGBA'),lay)

def read_frame(path,t=0):
    raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(t),'-i',str(path),'-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','-'])
    return Image.frombytes('RGB',(W,H),raw)

def camera(image,z=1,cx=960,cy=540):
    cw=W/z;ch=H/z;l=max(0,min(W-cw,cx-cw/2));t=max(0,min(H-ch,cy-ch/2));return image.crop((l,t,l+cw,t+ch)).resize((W,H),Image.Resampling.LANCZOS)

def real2sim():
    real=Image.open(CFG['real_photo']).convert('RGB').crop((0,300,1920,1380));sim=native_grade(read_frame(CFG['native_intro'],0))
    for i in range(175):
        p=ease((i/FPS-1)/3.5);edge=p*W;row=bytes(round(255*max(0,min(1,(edge-x+18)/36))) for x in range(W));mask=Image.frombytes('L',(W,1),row).resize((W,H));scene=Image.composite(sim,real,mask)
        yield title(scene,'From room to simulation.','Human-first recovery')

def interactive_physics():
    # Preserve every native camera/physics frame; duplicate, never synthesize, the15fall frames.
    for start,end,speed in [(0,3,1),(3,3.6,.5),(3.6,float(CFG['native_intro_duration_s']),1)]:
        dec=core.Decoder(CFG['native_intro'],start=start,source_duration=end-start,speed=speed)
        try:
            for i in range(round((end-start)/speed*FPS)):
                im=dec.next()
                if im is None:raise ValueError('Native physics/camera source ended early')
                vt=start+math.floor(i*speed)/FPS;im=native_grade(im);line='Interactive physics.'
                for phase in CFG.get('native_phase_labels',[]):
                    if phase['start_s']<=vt<phase['end_s']:line=phase['label'];break
                frame=title(im,line,'Interactive physics')
                if speed<1:text(ImageDraw.Draw(frame),(1520,64),'SLOW MOTION',25,'white',True)
                yield frame
        finally:dec.close()

def load_original_policy():
    # Explicit matched-view scene load: separate demo and original policy physics.
    info=core.probe(CFG['native_intro']);end=float(info['format']['duration'])-.04
    a=native_grade(read_frame(CFG['native_intro'],max(0,end-.001)));b=read_frame(CFG['full_task'],0)
    for i in range(25):yield title(Image.blend(a,b,ease(i/24)),'Original policy.','Original policy')

def original_task():
    with Path(CFG['pickup_csv']).open() as f:rows=list(csv.DictReader(f))
    times=[float(r['sim_s']) for r in rows]
    for start,end,speed in [(0,8,2),(8,21.92,1),(21.92,40,2),(40,55,1)]:
        dec=core.Decoder(CFG['full_task'],start=start,source_duration=end-start,speed=speed)
        try:
            for i in range(round((end-start)/speed*FPS)):
                image=dec.next()
                if image is None:raise ValueError('Original task ended early')
                source_t=start+i*speed/FPS
                line='Grasp.' if source_t<10.3 else 'Lift.' if source_t<21.92 else 'Carry.' if source_t<40 else 'Approach.' if source_t<50.24 else 'Slip.'
                im=title(image,line,'Original policy');d=ImageDraw.Draw(im)
                if speed>1:text(d,(1650,64),'PLAYBACK 2×',25,'white',True)
                if 8<=source_t<=16:
                    r=rows[max(0,bisect.bisect_right(times,source_t+.02001)-1)]
                    text(d,(1390,150),f"Lift {100*float(r['lift_m']):.1f} cm",31,'white',True)
                    text(d,(1390,194),f"Table support {float(r['table_support_N']):.1f} N",25,'#dceeee')
                # Outcome labels are derived from the fresh traces in prepare_media.
                yield im
        finally:dec.close()

def state_reuse():
    # v6 uses only the first five seconds: end-state memory illustration.
    last=read_frame(CFG['candidates']['C'],7.96);thumb=last.resize((480,270),Image.Resampling.LANCZOS)
    for i in range(125):
        t=i/FPS
        scene=last.filter(ImageFilter.GaussianBlur(3)).convert('RGBA');scene=Image.alpha_composite(scene,Image.new('RGBA',(W,H),(4,15,23,105)))
        p=ease((t-1)/3);sx=(1-p)**2*1100+2*(1-p)*p*850+p*p*430;sy=(1-p)**2*460+2*(1-p)*p*200+p*p*430;tw=round(480-300*p);th=round(tw*9/16)
        scene.paste(thumb.resize((tw,th),Image.Resampling.LANCZOS),(round(sx-tw/2),round(sy-th/2)));d=ImageDraw.Draw(scene)
        d.arc((310,310,550,550),-90,270,fill='#a5e3d9',width=3);text(d,(610,406),'Recovery memory',42,'white',True)
        caption='Remember successful experience.' if t<3 else 'Reuse useful physical starts.'
        yield title(scene,caption,'RSI · state reuse and evaluation')
