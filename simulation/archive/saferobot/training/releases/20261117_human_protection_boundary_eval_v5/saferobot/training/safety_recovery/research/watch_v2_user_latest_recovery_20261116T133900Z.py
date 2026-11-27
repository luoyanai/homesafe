#!/usr/bin/env python3
"""One bounded checkpoint evaluation and success-only native recording.

Never launches/restarts/stops training. It can terminate only its own CPU Kit
process group on resource pressure. Failure exits for diagnosis, not retries.
"""
import argparse,datetime,fcntl,hashlib,json,math,os,pathlib,shutil,signal,subprocess,time

B=pathlib.Path('/home/ly/saferobot')
T=B/'training'
POINTER=T/'CURRENT_SAFETY_QUALIFICATION.json'

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,d):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--check-only',action='store_true');args=ap.parse_args();c=read(args.config)
    for p,h in c['pinned_files'].items():
        if sha(p)!=h:raise RuntimeError('Pinned entry/config changed: '+p)
    if args.check_only:
        print(json.dumps({'config_valid':True,'entries_pinned':len(c['pinned_files']),'will_start_Kit':False}));return
    lock=open(str(POINTER)+'.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status={'status':'waiting_checkpoint','training_run':c['run'],'training_pid':c['training_pid'],'watcher_pid':os.getpid(),'target_iteration':c['target_iteration'],'max_evaluations':1,'same_full_disturbance':1.,'training_num_envs':2048,'record_only_after_actual_pass':True,'started_utc':stamp()}
    def update(**kw):status.update(kw,updated_utc=stamp());write(POINTER,status)
    def alive():
        p=pathlib.Path('/proc')/str(c['training_pid'])/'cmdline'
        return p.exists() and c['run'] in p.read_bytes().decode().replace('\0',' ') and read(T/'CURRENT_SAFETY_RECOVERY_RUN.json').get('run')==c['run']
    def resources():
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).splitlines()
        return free,[(int(a),int(v)) for a,v in (r.split(',') for r in rows) if v.strip().isdigit()]
    deadline=time.monotonic()+8*3600
    def wait_slot():
        while time.monotonic()<deadline:
            if not alive():raise RuntimeError('Training stopped/changed; no automatic continuation')
            free,apps=resources()
            if free>=3400 and not any(p!=c['training_pid'] and m>100 for p,m in apps):return
            time.sleep(30)
        raise RuntimeError('Bounded wait expired')
    def child(cmd,out):
        wait_slot();env=os.environ.copy();env.pop('DISPLAY',None);env.pop('XAUTHORITY',None);env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',PYTHONUNBUFFERED='1')
        with open(str(out)+'.log','w') as log:
            proc=subprocess.Popen(cmd,cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        update(cpu_child_group=proc.pid,cpu_output=str(out));limit=time.monotonic()+900
        reason=None
        while proc.poll() is None:
            free,apps=resources();own=0
            for pid,memory in apps:
                try:
                    if os.getpgid(pid)==proc.pid:own+=memory
                except ProcessLookupError:pass
            if free<512 or own>3072:reason='CPU Kit memory guard';break
            if not alive():reason='Training stopped or changed';break
            if time.monotonic()>limit:reason='CPU Kit bounded timeout';break
            time.sleep(2)
        if reason:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            raise RuntimeError(reason+'; only this watcher child was terminated')
        if proc.returncode:raise RuntimeError('CPU child failed; inspect '+str(out)+'.log')
        update(cpu_child_group=None)
    try:
        update()
        index=pathlib.Path(c['run'])/'checkpoint_index.jsonl';chosen=None
        while time.monotonic()<deadline:
            if not alive():raise RuntimeError('Training stopped or changed before checkpoint; no restart')
            if index.exists():
                rows=[json.loads(s) for s in index.read_text().splitlines() if s]
                eligible=[r for r in rows if r.get('iteration_label',-1)>=c['target_iteration'] and r.get('cumulative_optimizer_updates',0)>=c['target_optimizer_updates']]
                if eligible:chosen=max(eligible,key=lambda r:(r.get('iteration_label',-1),r.get('cumulative_optimizer_updates',0)));break
            time.sleep(30)
        if chosen is None:raise RuntimeError('No meaningful checkpoint within bounded wait')
        model=pathlib.Path(chosen['path']);modelsha=chosen['sha256']
        if sha(model)!=modelsha:raise RuntimeError('Checkpoint archive hash mismatch')
        tag='trained'+str(chosen['iteration_label'])+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        parent=T/'logs/safety_recovery/teacher_support_recovery_v2_qualification';parent.mkdir(parents=True,exist_ok=True);out=parent/tag
        update(status='evaluating',checkpoint=str(model),checkpoint_sha256=modelsha)
        common=['--checkpoint',str(model),'--checkpoint_sha256',modelsha,'--training_code_root',c['bundle'],'--visual_scene',c['visual_scene'],'--visual_audit',c['visual_audit']]
        child([c['python_entry'],c['eval_entry'],*common,'--candidate_bundle',c['release'],'--candidate_manifest_sha256',c['manifest_sha256'],'--output',str(out),'--steps','999'],out)
        report=out/'actual_trained_evaluation_report.json';d=read(report)
        if d.get('status')!='completed' or not d.get('actual_evaluation_pass'):
            update(status='needs_targeted_diagnosis',evaluation_report=str(report),video_created=False);return
        end=max(json.loads(s).get('elapsed_s',0.) for s in (out/'physical_trace.jsonl').read_text().splitlines())
        steps=min(998,2*math.ceil((end+.40)/.04))
        video_out=T/'logs/paper_assets'/('safety_v2_'+tag)
        update(status='recording_passed_policy',evaluation_report=str(report))
        child([c['python_entry'],c['record_entry'],*common,'--passed_evaluation_report',str(report),'--output',str(video_out),'--steps',str(steps),'--width','640','--height','360','--samples','1','--physics_solver','cpu','--min_free_vram_mib','3400','--reserve_vram_mib','768','--max_recorder_vram_mib','2800'],video_out)
        vr=read(video_out/'recording_report.json')
        if vr.get('status')!='completed' or not vr.get('clean_recovery') or not vr.get('table_bimanual_load_seen'):
            update(status='recorded_repeat_did_not_qualify',private_recording_report=str(video_out/'recording_report.json'),video_approved=False);return
        snapshot=video_out/'policy_snapshot';snapshot.mkdir();shutil.copy2(model,snapshot/model.name);shutil.copy2(pathlib.Path(c['release'])/'code_manifest.json',snapshot/'code_manifest.json')
        write(snapshot/'checkpoint_archive_record.json',chosen)
        artifact={'schema':'saferobot.actual_trained_safety_recovery.v2','created_utc':stamp(),'video':str(video_out/'actual_safety_policy.mp4'),'video_sha256':sha(video_out/'actual_safety_policy.mp4'),'checkpoint':str(snapshot/model.name),'checkpoint_sha256':modelsha,'source_bundle':c['bundle'],'source_manifest_sha256':c['manifest_sha256'],'training_num_envs':2048,'training_solver':'GPU','evaluation_solver':'CPU','not_a_matched_GPU_success_rate':True,'evaluation_report':str(report),'recording_report':str(video_out/'recording_report.json'),'physical_trace':str(video_out/'physical_trace.jsonl'),'frame_timeline':str(video_out/'video_timeline.jsonl'),'same_full_disturbance':1.,'table_bimanual_support':True,'clean_recovery':True,'evaluation_successes':1,'evaluation_episodes':1,'video_repeat_successes':1,'broad_robustness_claimed':False}
        write(video_out/'paper_artifact.json',artifact)
        for p in [T/'paper_records/index.json',T/'logs/paper_assets/index.json']:
            data=read(p);data.setdefault('safety_policy_evaluations',[]).append(artifact);data.update(latest_safety_policy_video=artifact['video'],latest_safety_policy_manifest=str(video_out/'paper_artifact.json'),updated_utc=stamp());write(p,data)
        update(status='qualified_video_ready',video=artifact['video'],artifact=str(video_out/'paper_artifact.json'),video_approved=True,training_continues=alive())
    except BaseException as error:
        update(status='stopped_needs_attention',error=repr(error),training_never_signaled=True)
        raise

if __name__=='__main__':main()
