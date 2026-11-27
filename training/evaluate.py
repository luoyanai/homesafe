#!/usr/bin/env python3
"""Evaluate a new safety checkpoint using its own verified source, without learning."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
import train

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--code-root',type=Path)
 p.add_argument('--isaac-sim',default=os.environ.get('ISAAC_SIM_ROOT'))
 p.add_argument('--output',required=True,type=Path);p.add_argument('--num-envs',type=int,default=4)
 p.add_argument('--steps',type=int,default=400);p.add_argument('--difficulty',type=float,default=1.)
 p.add_argument('--video',action='store_true',help='One native 8-second policy video at the original disturbance; use --num-envs 1')
 p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 if not a.isaac_sim:p.error('Set ISAAC_SIM_ROOT')
 if not a.checkpoint.is_file():p.error('Checkpoint missing')
 if a.num_envs<1 or a.steps<1 or not 0<=a.difficulty<=1:p.error('Invalid evaluation bounds')
 if a.video and (a.num_envs!=1 or a.steps!=400 or a.difficulty!=1.):p.error('--video requires --num-envs 1, --steps 400, --difficulty 1')
 args=SimpleNamespace(isaac_sim=a.isaac_sim,output=str(a.output),num_envs=a.num_envs,iterations=1,
 save_interval=1,seed=191,mode='iterative',family='evaluation_only',learning_rate=3e-5,
 code_root=str(a.code_root) if a.code_root else None,resume=str(a.checkpoint),initialize_from=None)
 try:command=train.build(args)
 except ValueError as e:p.error(str(e))
 i=command.index('/home/ly/Isaac/isaac-sim/python.sh');entry=Path(command[i+1]).with_name('evaluate_checkpoint.py')
 code=entry.parent.parent;sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
 command=command[:i+1]+[str(entry),'--checkpoint','/tmp/safe-rsi-model.pt','--checkpoint_sha256',sha,
 '--training_code_root',str(code),'--output','/tmp/safe-rsi-output/evaluation',
 '--num_envs',str(a.num_envs),'--steps',str(a.steps),'--fixed_difficulty',str(a.difficulty)]
 if a.video:
  helper=train.HIST/'training/releases/20261117_human_protection_boundary_eval_v5/saferobot/training/safety_recovery'
  command=command[:i+1]+[str(helper/'experiments/paired_protection_v1/run_trial.py'),
  '--checkpoint','/tmp/safe-rsi-model.pt','--checkpoint_sha256',sha,'--training_code_root',str(code),
  '--output','/tmp/safe-rsi-output/evaluation','--case','test_strength100','--label','Development checkpoint',
  '--mode','actor','--physics_solver','cpu','--video','--visual_scene',str(helper/'assets/room_eval_visual.usdc'),
  '--visual_audit',str(helper/'assets/room_eval_visual.audit.json')]
 receipt=dict(command=command,training=False,checkpoint_sha256=sha,optimizer_created=False)
 if a.dry_run:print(json.dumps(receipt,indent=2));return
 if not shutil.which('bwrap'):p.error('Install bubblewrap')
 if a.output.exists():p.error('Use a new output directory')
 for name in ('data','cache','var_tmp'):(train.REPO/'.runtime/kit-cache'/name).mkdir(parents=True,exist_ok=True)
 a.output.mkdir(parents=True);(a.output/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
 sys.exit(subprocess.call(command))
if __name__=='__main__':main()
