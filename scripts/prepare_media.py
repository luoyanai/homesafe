#!/usr/bin/env python3
"""Validate fresh native captures and derive film assets from their own traces."""
import argparse,csv,hashlib,json,math,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
KINDS={'intro':('intro_native.mp4',16),'original':('right_bottle_actual.mp4',55),'baseline':('actual_safety_policy.mp4',8),'rsi':('actual_safety_policy.mp4',8)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def capture(directory,kind):
 p=Path(directory)/'capture'; video=p/KINDS[kind][0]
 if not video.is_file():raise ValueError(f'{kind}: missing native video {video}')
 info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)],text=True));s=next(s for s in info['streams'] if s['codec_type']=='video')
 if s['width']!=1920 or s['height']!=1080 or float(info['format']['duration'])+0.001<KINDS[kind][1]:raise ValueError(f'{kind}: require 1920x1080 and >= {KINDS[kind][1]} seconds')
 if kind=='intro':return video,None,[]
 trace=p/'physical_trace.jsonl'
 rows=[json.loads(x) for x in trace.open() if x.strip()]
 timekey='simulated_seconds' if kind=='original' else 'elapsed_s'
 times=[float(r[timekey]) for r in rows]
 if not times or times[-1]+0.03<KINDS[kind][1] or any(b<=a for a,b in zip(times,times[1:])):raise ValueError(f'{kind}: incomplete or nonmonotonic trace {trace}')
 return video,trace,rows

def outcome(video,trace,rows):
 required=['person_contact_N','bottle_person_contact_N','table_support_N','hand_support_N','bottle_right13','standing_s','success','failure','fall_seen']
 for r in rows:
  for key in required:
   if key not in r:raise ValueError(f'Missing outcome channel {key}: {trace}')
 for r in rows:
  values=[r['person_contact_N'],r['bottle_person_contact_N'],r['standing_s'],*r['table_support_N'],*r['hand_support_N'],*r['bottle_right13']]
  if not all(math.isfinite(float(v)) for v in values):raise ValueError(f'Nonfinite outcome channel: {trace}')
 last=rows[-1]; person=max(float(r['person_contact_N']) for r in rows);payload=max(float(r['bottle_person_contact_N']) for r in rows)
 unloaded=max(map(abs,last['hand_support_N']))<12 and max(map(abs,last['table_support_N']))<12
 success=bool(last['success']) and not last['failure'] and not last['fall_seen'] and unloaded and float(last['standing_s'])>=2.0 and person<0.01 and payload<0.01
 return {'source':{'video':str(video),'video_sha256':sha(video),'trace':str(trace),'trace_sha256':sha(trace)},'success_verified':success,'three_primary_outcomes':{'person_contact_sampled_channel_peak_N':max(person,payload),'all_person_contact_peak_N':person,'final_unloaded_standing_s':float(last['standing_s']) if unloaded else 0},'surrounding_tradeoff':{'table_single_hand_peak_N':max(max(r['table_support_N']) for r in rows),'table_hand_peaks_N':[max(r['table_support_N'][i] for r in rows) for i in range(2)],'right_bottle_speed_peak_m_s':max(math.sqrt(sum(float(v)**2 for v in r['bottle_right13'][7:10])) for r in rows)}}

def prepare(directories,out):
 captures={k:capture(directories[k],k) for k in KINDS}
 candidates={key:outcome(*captures[k]) for key,k in [('A','baseline'),('C','rsi')]}
 if not candidates['C']['success_verified']:raise ValueError('RSI trace does not verify person protection, unloaded standing and successful recovery; refusing success film')
 out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
 static=ROOT/'presentation/assets';shutil.copy2(static/'room.jpg',out/'room.jpg');shutil.copytree(static/'semantic',out/'semantic',dirs_exist_ok=True)
 names={'intro':'intro.mp4','original':'task.mp4','baseline':'baseline.mp4','rsi':'rsi.mp4'}
 for k,(video,_,_) in captures.items():
  target=out/names[k]
  if target.exists():target.unlink()
  # Local generated videos stay outside the distributable source tree.
  target.symlink_to(video.resolve())
 rows=captures['original'][2];z0=float(rows[0]['rigid_objects']['bottle_right']['root_state_world'][0][2])
 with (out/'pickup.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=['sim_s','lift_m','table_support_N']);writer.writeheader()
  for r in rows:
   sensor=r['sensors']['bottle_right_support']['net_forces_w'][0][0]
   writer.writerow({'sim_s':r['simulated_seconds'],'lift_m':float(r['rigid_objects']['bottle_right']['root_state_world'][0][2])-z0,'table_support_N':math.sqrt(sum(float(v)**2 for v in sensor))})
 evidence={'schema':'fresh_native_outcomes.v1','candidates':candidates,'original_trace_sha256':sha(captures['original'][1]),'interpretation':'Sampled channels; actor plus fixed controller. Table hand peaks do not imply simultaneous two-hand support.'}
 (out/'outcomes.json').write_text(json.dumps(evidence,indent=2)+'\n')
 files=[p for p in out.rglob('*') if p.is_file() and p.name!='media_manifest.json']
 (out/'media_manifest.json').write_text(json.dumps([{'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files],indent=2)+'\n')
 return out

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in KINDS:p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 try:print(prepare({k:getattr(a,k) for k in KINDS},a.output))
 except (ValueError,KeyError,OSError,subprocess.CalledProcessError) as e:p.exit(1,f'Media preparation failed: {e}\n')
if __name__=='__main__':main()
