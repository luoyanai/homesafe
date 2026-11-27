import hashlib,json,math,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
W,H,FPS=1920,1080,25
import os
REG=os.environ.get('RENDER_FONT_REGULAR','/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf')
BOLD=os.environ.get('RENDER_FONT_BOLD','/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf')
INK='#162c38'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def font(n,b=False):return ImageFont.truetype(BOLD if b else REG,n)

def text(d,xy,s,n=28,c=INK,b=False):d.text(xy,s,font=font(n,b),fill=c)

def probe(p):return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(p)],text=True))

def ease(t):t=max(0,min(1,t));return t*t*(3-2*t)

def fit(im,w,h,fx=.48,fy=.5):
    scale=max(w/im.width,h/im.height)
    if scale>1.001:raise ValueError('Native source would be upscaled')
    sw=round(w/scale);sh=round(h/scale);x=round((im.width-sw)*fx);y=round((im.height-sh)*fy)
    return im.crop((x,y,x+sw,y+sh)).resize((w,h),Image.Resampling.LANCZOS)

def read_exact(stream,n):
    out=bytearray()
    while len(out)<n:
        chunk=stream.read(n-len(out))
        if not chunk:break
        out.extend(chunk)
    return bytes(out)

class Decoder:
    def __init__(self,path,start=0,source_duration=8,speed=1,w=W,h=H,fx=.48,fy=.5,zoom=1):
        source=probe(path);s=next(s for s in source['streams'] if s['codec_type']=='video')
        # Crop first in native coordinates. Resizing only reduces native pixels.
        cw=min(s['width'],round(s['height']*w/h));ch=min(s['height'],round(s['width']*h/w));cw=round(cw/zoom);ch=round(ch/zoom)
        if s['width']<w or s['height']<h:raise ValueError('Source below native target resolution: '+str(path))
        if zoom>1.15:raise ValueError('Fullframe editorial crop is limited to15percent; never AI super-resolution')
        x=round((s['width']-cw)*fx);y=round((s['height']-ch)*fy)
        filt=f'crop={cw}:{ch}:{x}:{y},scale={w}:{h},setpts=(PTS-STARTPTS)/{speed},fps={FPS}'
        self.process=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-threads','2','-ss',str(start),'-t',str(source_duration),'-i',str(path),'-vf',filt,'-an','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],stdout=subprocess.PIPE)
        self.w=w;self.h=h;self.path=str(path)
    def next(self):
        raw=read_exact(self.process.stdout,self.w*self.h*3)
        return Image.frombytes('RGB',(self.w,self.h),raw) if len(raw)==self.w*self.h*3 else None
    def close(self):
        self.process.stdout.close()
        if self.process.poll() is None:self.process.terminate()
        self.process.wait()

def encode(path,frames):
    p=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','18','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    count=0
    try:
        for im in frames:p.stdin.write(im.convert('RGB').tobytes());count+=1
    finally:p.stdin.close()
    if p.wait()!=0:raise RuntimeError('Encoder failed')
    return count

def scene_layer(title,kicker,caption='',tag=''):
    im=Image.new('RGBA',(W,H));d=ImageDraw.Draw(im)
    for y in range(805,H):d.line((0,y,W,y),fill=(8,20,26,round(170*((y-805)/275)**1.3)))
    for y in range(150):d.line((0,y,W,y),fill=(8,20,26,round(65*(1-y/150))))
    text(d,(68,42),kicker.upper(),23,'#c5ece8',True)
    text(d,(65,919),title,53,'white',True)
    if caption:text(d,(68,990),caption,27,'#e4eded')
    if tag:
        box=d.textbbox((0,0),tag,font=font(24,True));tw=box[2]-box[0]
        d.rounded_rectangle((W-90-tw,42,W-56,88),radius=23,fill=(244,247,248,220));text(d,(W-73-tw,52),tag,24,INK,True)
    return im
