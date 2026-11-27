#!/usr/bin/env python3
"""One actual-trained rendered verification; never signals training or retries Kit."""
import argparse,datetime,fcntl,hashlib,json,os,pathlib,shutil,signal,subprocess,time
B=pathlib.Path('/home/ly/saferobot');T=B/'training';POINTER=T/'CURRENT_SAFETY_QUALIFICATION.json'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,d):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--check-only',action='store_true');a=ap.parse_args();c=read(a.config)
 for p,h in c['pinned_files'].items():
  if sha(p)!=h:raise ValueError('Entry pin mismatch: '+p)
 if sha(pathlib.Path(c['release'])/'code_manifest.json')!=c['manifest_sha256']:raise ValueError('Source manifest mismatch')
 if c['manifest_sha256']!='45bfe59516ec40f24edd537ab7f36efb4224a2faf43535f16ddbb3239914ea13':raise ValueError('Wrong production family')
 if c['target_iteration']!=130 or c['target_optimizer_updates']!=5440:raise ValueError('Meaningful new PPO threshold changed')
 if a.check_only:print(json.dumps(dict(config_valid=True,will_start_Kit=False)));return
 if not c.get('training_pid') or not c.get('run'):raise ValueError('Explicit live production run/PID required')
 lock=open(str(POINTER)+'.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=dict(status='waiting_checkpoint',training_run=c['run'],training_pid=c['training_pid'],watcher_pid=os.getpid(),target_iteration=130,target_optimizer_updates=5440,max_rendered_verifications=1,controller_candidate_not_trained=True,controller_overrides={'adaptive_support_recovery':True,'recovery_time_limit_s':24.},original_training_limit_s=20.,extended_observation_s=24.,not_original20s_qualification=True,verification_is_recording=True,previous_failed_candidate06_report=c['previous_failed_candidate06_report'],previous_unqualified_model120_report=c['previous_unqualified_model120_report'],user_requested_latest_fixed_point=True,started_utc=stamp())
 def update(**kw):state.update(kw,updated_utc=stamp());write(POINTER,state)
 def alive():
  p=pathlib.Path('/proc')/str(c['training_pid'])/'cmdline'
  if not p.exists():return False
  cmd=p.read_bytes().decode().replace('\0',' ');pointer=read(T/'CURRENT_SAFETY_RECOVERY_RUN.json')
  return c['run'] in cmd and str(pathlib.Path(c['bundle'])/'safety_recovery/train.py') in cmd and pointer.get('run')==c['run']
 def resources():
  free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip());lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).splitlines()
  return free,[(int(p),int(m))for p,m in (x.split(',')for x in lines)if m.strip().isdigit()]
 deadline=time.monotonic()+8*3600;proc=None
 try:
  update();chosen=None
  while time.monotonic()<deadline:
   if not alive():raise RuntimeError('Training context stopped/changed; no restart')
   index=pathlib.Path(c['run'])/'checkpoint_index.jsonl'
   if index.exists():
    rows=[json.loads(x)for x in index.read_text().splitlines()if x];eligible=[r for r in rows if r.get('iteration_label')==130 and r.get('cumulative_optimizer_updates')==5440 and r.get('sha256')=='ab857ac9ab357dbad5392ce245a46e6739b14bb1e118d602bdfd71553e840a54']
    if eligible:chosen=eligible[0];break
   time.sleep(30)
  if chosen is None:raise RuntimeError('Checkpoint wait deadline')
  model=pathlib.Path(chosen['path']);modelsha=chosen['sha256']
  if sha(model)!=modelsha:raise RuntimeError('Saved model SHA mismatch')
  while time.monotonic()<deadline:
   if not alive():raise RuntimeError('Training context changed')
   free,apps=resources()
   if free>=3300 and not any(p!=c['training_pid']and m>100 for p,m in apps):break
   time.sleep(30)
  else:raise RuntimeError('Resource wait deadline')
  tag='adaptive_candidate05_observe24_trained'+str(chosen['iteration_label'])+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=T/'logs/paper_assets'/tag;out.parent.mkdir(parents=True,exist_ok=True)
  cmd=[c['python_entry'],c['record_entry'],'--checkpoint',str(model),'--checkpoint_sha256',modelsha,'--training_code_root',c['bundle'],'--source_manifest_sha256',c['manifest_sha256'],'--candidate_bundle',c['candidate_bundle'],'--candidate_manifest_sha256',c['candidate_manifest_sha256'],'--visual_scene',c['visual_scene'],'--visual_audit',c['visual_audit'],'--output',str(out),'--steps','1198','--width','640','--height','360','--samples','1','--physics_solver','cpu','--min_free_vram_mib','3300','--reserve_vram_mib','768','--max_recorder_vram_mib','2800']
  env=os.environ.copy();env.pop('DISPLAY',None);env.pop('XAUTHORITY',None);env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',PYTHONUNBUFFERED='1')
  with open(str(out)+'.log','w')as log:proc=subprocess.Popen(cmd,cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  update(status='rendered_verifying',checkpoint=str(model),checkpoint_sha256=modelsha,cpu_child_group=proc.pid,output=str(out));limit=time.monotonic()+900
  while proc.poll()is None:
   free,apps=resources();own=0
   for pid,mem in apps:
    try:
     if os.getpgid(pid)==proc.pid:own+=mem
    except ProcessLookupError:pass
   if free<512 or own>3072 or not alive()or time.monotonic()>limit:
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    raise RuntimeError('Only own recorder terminated: resource/context/time guard')
   time.sleep(2)
  update(cpu_child_group=None);rp=out/'recording_report.json';r=read(rp)
  if proc.returncode or r.get('status')!='completed' or not r.get('strict_final_visible_success'):
   update(status='needs_targeted_diagnosis',private_recording_report=str(rp),video_approved=False,no_automatic_retry=True);return
  subprocess.run(['ffmpeg','-v','error','-i',str(out/'actual_safety_policy.mp4'),'-f','null','-'],check=True,timeout=60)
  evidence=out/'policy_snapshot';evidence.mkdir();shutil.copy2(model,evidence/model.name);shutil.copy2(pathlib.Path(c['release'])/'code_manifest.json',evidence/'code_manifest.json');write(evidence/'checkpoint_archive_record.json',chosen);shutil.copy2(a.config,evidence/'watcher_config.json')
  artifact=dict(schema='saferobot.adaptive_support_controller_candidate.v1',created_utc=stamp(),video=str(out/'actual_safety_policy.mp4'),video_sha256=sha(out/'actual_safety_policy.mp4'),checkpoint=str(evidence/model.name),checkpoint_sha256=modelsha,source_bundle=c['bundle'],source_manifest_sha256=c['manifest_sha256'],candidate_bundle=c['candidate_bundle'],candidate_manifest_sha256=c['candidate_manifest_sha256'],controller_candidate_not_trained=True,controller_overrides={'adaptive_support_recovery':True,'recovery_time_limit_s':24.},original_training_limit_s=20.,extended_observation_s=24.,not_original20s_qualification=True,training_num_envs=2048,training_solver='GPU',evaluation_solver='CPU',not_matched_GPU_success_rate=True,verification_and_video_same_episode=True,recording_report=str(rp),physical_trace=str(out/'physical_trace.jsonl'),frame_timeline=str(out/'video_timeline.jsonl'),strict_final_visible_success=True,broad_robustness_claimed=False)
  write(out/'paper_artifact.json',artifact)
  update(status='candidate_recording_awaiting_root_review',video=artifact['video'],artifact=str(out/'paper_artifact.json'),video_approved=False,requires_root_visual_review=True,training_continues=alive())
 except BaseException as e:update(status='stopped_needs_attention',error=repr(e),training_never_signaled=True,no_automatic_retry=True);raise
if __name__=='__main__':main()
