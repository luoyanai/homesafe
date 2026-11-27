#!/usr/bin/env python3
"""Portable recorded-rollout compositor; does not run physics or training."""
import argparse,json,math,subprocess,itertools,shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageChops,ImageFilter
import core
import scenes as old
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
W,H,FPS=1920,1080,25
E={}
ASSETS=HERE/'assets'
PATHS=old.CFG['candidates'];T=core.text
def approach():
 d=core.Decoder(old.CFG['full_task'],start=45,source_duration=4)
 try:
  for _ in range(100):
   im=d.next()
   if im is None:raise ValueError('Missing approach frame')
   yield old.title(im,'Approach the wet floor.','Revisit the critical moment')
 finally:d.close()

def branch():
 start=old.read_frame(old.CFG['full_task'],48.96);panels=Image.new('RGB',(W,H))
 for j,k in enumerate('AC'):panels.paste(core.fit(old.read_frame(PATHS[k],0),960,1080,fx=.43),(960*j,0))
 for i in range(40):
  im=Image.blend(start,panels,core.ease(i/20)).convert('RGBA')
  im=old.title(im,'Two recoveries. The same disturbance.','Simulation branches · shared reset state')
  if i>=15:
   d=ImageDraw.Draw(im);T(d,(70,145),'Baseline policy',32,'white',True);T(d,(1030,145),'RSI protective policy',32,'#b2e3d9',True)
  yield im

def action(k):
 dec=core.Decoder(PATHS[k]);label='Baseline policy' if k=='A' else 'RSI protective policy'
 try:
  for _ in range(200):
   im=dec.next()
   if im is None:raise ValueError('Incomplete native action')
   im=im.convert('RGBA');d=ImageDraw.Draw(im)
   T(d,(64,44),'RECORDED RECOVERY ATTEMPT',23,'#c9e8e2',True)
   T(d,(62,86),label,43,'white',True)
   yield im
 finally:dec.close()

def node(d,center,anchor,name,value,detail,color):
 cx,cy=center
 d.line((anchor,center),fill=color,width=2);d.ellipse((anchor[0]-4,anchor[1]-4,anchor[0]+4,anchor[1]+4),fill=color)
 d.ellipse((cx-133,cy-77,cx+133,cy+77),fill=(9,30,38,235),outline=color,width=3)
 for y,line,size,bold in [(cy-45,name,32,True),(cy-3,value,27,True),(cy+33,detail,19,False)]:
  width=d.textlength(line,font=core.font(size,bold));T(d,(cx-width/2,y),line,size,'white' if bold else color,bold)

def value_graph():
 # Shared scene-semantic canvas, not an end-state segmentation or learned value graph.
 rgb=Image.open(old.CFG['value_assets']['rgb']).convert('RGBA');base=rgb.filter(ImageFilter.GaussianBlur(2.5))
 base=Image.alpha_composite(base,Image.new('RGBA',(W,H),(4,15,23,65)))
 native=Path(old.CFG['value_assets']['rgb']).parent
 masks={k:Image.open(native/(k+'_mask.png')).convert('L') for k in ['human','desk','chair','bottle','wet_hazard']}
 colors=['#ed9b9f','#e5c180','#78d5dd','#b4e7df']
 groups=[['human'],['desk','chair','bottle'],['wet_hazard'],['human','desk','chair']]
 merged=[];halos=[]
 for group in groups:
  mask=Image.new('L',(W,H))
  for k in group:mask=ImageChops.lighter(mask,masks[k])
  merged.append(mask);halos.append(ImageChops.subtract(mask,mask.filter(ImageFilter.MinFilter(5))).filter(ImageFilter.GaussianBlur(5)))
 ma=E['candidates']['A'];mc=E['candidates']['C']
 contactA=ma['three_primary_outcomes']['person_contact_sampled_channel_peak_N'];contactC=mc['three_primary_outcomes']['person_contact_sampled_channel_peak_N']
 support=mc['surrounding_tradeoff']['table_single_hand_peak_N'];speed=mc['surrounding_tradeoff']['right_bottle_speed_peak_m_s'];stable=mc['three_primary_outcomes']['final_unloaded_standing_s']
 for i in range(300):
  t=i/FPS;phase=0 if t<3 else 1 if t<6 else 2 if t<8 else 3;local=t-[0,3,6,8][phase];reveal=core.ease(local/.65)
  scene=base.copy();scan=Image.new('L',(W,H));ImageDraw.Draw(scan).rectangle((0,0,round(W*reveal),H),fill=255)
  for raw,alpha in [(merged[phase],.16),(halos[phase],.6)]:
   mask=ImageChops.multiply(raw,scan);overlay=Image.new('RGBA',(W,H),colors[phase]);overlay.putalpha(mask.point(lambda v:round(v*alpha)));scene=Image.alpha_composite(scene,overlay)
  diagram=Image.new('RGBA',(W,H));d=ImageDraw.Draw(diagram)
  p=(440,255);s=(1470,800);r=(1490,415)
  if phase==3:
   for a,b in [(p,s),(s,r)]:
    mid=((a[0]+b[0])/2,(a[1]+b[1])/2-110);points=[]
    for j in range(65):
     u=j/64;points.append(((1-u)**2*a[0]+2*(1-u)*u*mid[0]+u*u*b[0],(1-u)**2*a[1]+2*(1-u)*u*mid[1]+u*u*b[1]))
    d.line(points[:max(2,round(len(points)*reveal))],fill='#9edbd0',width=3)
  if phase==0:
   node(d,p,(1038,224),'Person',f'{contactA:.2f} → {contactC:.2f} N','payload contact peak','#ed9b9f')
  elif phase==1:
   node(d,s,(1298,698),'Support',f'{support:.0f} N peak','RSI table contact','#e5c180')
   node(d,r,(1189,354),'Payload',f'{speed:.2f} m/s','released speed peak','#b4e7df')
  elif phase==2:
   anchor=(878.707,855.344);tip=(823.687,966.409);d.line((anchor,tip),fill='#8bdee4',width=8)
   dx=tip[0]-anchor[0];dy=tip[1]-anchor[1];nn=math.hypot(dx,dy);ux=dx/nn;uy=dy/nn
   d.polygon([tip,(tip[0]-18*ux+9*uy,tip[1]-18*uy-9*ux),(tip[0]-18*ux-9*uy,tip[1]-18*uy+9*ux)],fill='#8bdee4')
   T(d,(1080,858),'Surface slip · 1.00 m/s · 2 s',28,'#d8efeb',True)
  else:
   node(d,p,(1038,224),'Person',f'{contactC:.2f} N contact','selected RSI result','#ed9b9f')
   node(d,s,(1298,698),'Support','Unloaded','both hands at end','#e5c180')
   node(d,r,(1010,650),'Recovery',f'{stable:.2f} s','stable, unloaded','#b4e7df')
  diagram.putalpha(diagram.getchannel('A').point(lambda v:round(v*reveal)));scene=Image.alpha_composite(scene,diagram)
  line=['Protect the person.','Use support. Account for contact.','Same slip. Different recovery.','Protection guides the choice.'][phase]
  scene=old.title(scene,line,'Protection value map')
  if phase==0:T(ImageDraw.Draw(scene),(1470,55),'BASELINE → RSI',25,'#d7ece7',True)
  yield scene

def memory():
 # Restore the praised V4 visual language; illustration of actual state-reuse mechanism.
 gen=old.state_reuse()
 try:
  for i,im in enumerate(gen):
   if i==125:break
   yield im
 finally:gen.close()

def selection():
 images={k:old.read_frame(PATHS[k],7.96) for k in 'AC'}
 for i in range(100):
  t=i/FPS;im=Image.new('RGB',(W,H))
  for j,k in enumerate('AC'):im.paste(core.fit(images[k],960,1080,fx=.43),(j*960,0))
  im=im.convert('RGBA');shade=Image.new('RGBA',(W,H));ImageDraw.Draw(shade).rectangle((0,0,960,H),fill=(4,19,24,125));im=Image.alpha_composite(im,shade);d=ImageDraw.Draw(im)
  if t<1.2:
   T(d,(60,70),'Baseline policy',35,'#efa7a0',True);T(d,(1020,70),'RSI protective policy',35,'#b4e7df',True)
   T(d,(65,920),'Choose protection and stable recovery.',47,'white',True)
  else:
   u=core.ease((t-1.2)/1.8);width=round(960+960*u);left=round(960*(1-u));sx=max(0,min(W-width,1000-width/2));crop=images['C'].crop((sx,0,sx+width,H));im.paste(crop,(left,0));d=ImageDraw.Draw(im)
   if u>.7:
    T(d,(62,58),'SELECTED RECOVERY',24,'#b6e5db',True);T(d,(60,116),'RSI protective policy',46,'white',True)
    T(d,(65,208),'Person protected · hands unloaded · stable',29,'#d7ede7')
    T(d,(65,952),'Retain safe recoveries. Reuse experience.',31,'white',True)
  yield im

def bridge(a,b):
 x=old.read_frame(a['path'],max(0,a['duration_s']-.041));y=old.read_frame(b['path'],0)
 for i in range(12):
  u=core.ease(i/11);blur=math.sin(math.pi*u)*2.5
  yield Image.blend(old.camera(x,1+.012*u).filter(ImageFilter.GaussianBlur(blur)),old.camera(y,1+.012*(1-u)).filter(ImageFilter.GaussianBlur(blur)),u)

def check():
    for binary in ['ffmpeg','ffprobe']:
        if not shutil.which(binary):raise RuntimeError('Missing '+binary)
    core.font(24);core.font(24,True)
    manifest_path=ASSETS/'media_manifest.json'
    if not manifest_path.is_file():raise ValueError('Run scripts/prepare_media.py first: missing '+str(manifest_path))
    for asset in json.loads(manifest_path.read_text()):
        p=ASSETS/asset['path']
        if not p.is_file() or p.stat().st_size!=asset['bytes'] or core.sha(p)!=asset['sha256']:raise ValueError('Fresh asset integrity failed: '+str(p))
    if not E['candidates']['C']['success_verified']:raise ValueError('Fresh RSI evidence does not verify successful recovery')
    for k,video in [('A',PATHS['A']),('C',PATHS['C'])]:
        source=E['candidates'][k]['source']
        if core.sha(video)!=source['video_sha256']:raise ValueError('Outcome/video mismatch: '+k)
        if core.sha(source['trace'])!=source['trace_sha256']:raise ValueError('Outcome/trace mismatch: '+k)
    print('PASS: generated media manifest, fresh outcomes, tools and fonts verified',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-dir',type=Path,default=ROOT/'outputs/reproduction/media')
    parser.add_argument('--check',action='store_true');parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/film')
    parser.add_argument('--sample',type=int,help='Render at most N frames from each chapter; diagnostic only')
    args=parser.parse_args()
    global ASSETS,E,PATHS
    ASSETS=args.assets_dir.resolve();old.configure(ASSETS);PATHS=old.CFG['candidates']
    E=json.loads((ASSETS/'outcomes.json').read_text());check()
    functions=[('real2sim',old.real2sim),('interactive_physics',old.interactive_physics),('load_original',old.load_original_policy),('original_task_0to55',old.original_task),('shared_approach',approach),('simulation_branches',branch),('baseline_action',lambda:action('A')),('rsi_action',lambda:action('C')),('protection_value_map',value_graph),('rsi_state_memory',memory),('selection',selection)]
    if args.check or args.dry_run:
        print('Plan: '+', '.join(k for k,_ in functions)+'; 6 editorial bridges; target 2801 frames / 112.04 s. No simulation or training.');return
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);timeline=[]
    def encode(name,frames):
        path=out/(name+'.mp4')
        if args.sample:frames=itertools.islice(frames,args.sample)
        n=core.encode(path,frames);r=dict(chapter=name,path=str(path),frames=n,duration_s=n/FPS,sha256=core.sha(path));print('READY',name,n,flush=True);return r
    chapters=[encode(name,fn()) for name,fn in functions]
    pairs={('original_task_0to55','shared_approach'),('simulation_branches','baseline_action'),('baseline_action','rsi_action'),('rsi_action','protection_value_map'),('protection_value_map','rsi_state_memory'),('rsi_state_memory','selection')}
    for i,r in enumerate(chapters):
        if i and (chapters[i-1]['chapter'],r['chapter']) in pairs:timeline.append(encode('bridge_'+chapters[i-1]['chapter']+'_to_'+r['chapter'],bridge(chapters[i-1],r)))
        timeline.append(r)
    listing=out/'concat.txt';listing.write_text(''.join("file '"+r['path'].replace("'","'\\''")+"'\n" for r in timeline))
    movie=out/'human_first_recovery_v6.mp4'
    subprocess.run(['ffmpeg','-v','error','-nostdin','-f','concat','-safe','0','-i',str(listing),'-c','copy','-movflags','+faststart',str(movie)],check=True)
    n=sum(r['frames'] for r in timeline)
    if not args.sample and n!=2801:raise ValueError('Unexpected full-film length: '+str(n))
    for r in timeline:r['path']=str(Path(r['path']).relative_to(out))
    receipt=dict(frames=n,duration_s=n/FPS,movie=movie.name,sha256=core.sha(movie),chapters=timeline,diagnostic_sample=bool(args.sample),scope='Recomposition of recorded physical rollouts; no new simulation or training.',sources=json.loads((ASSETS/'media_manifest.json').read_text()))
    (out/'render_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('FINAL',movie,n,n/FPS,flush=True)

if __name__=='__main__':main()
