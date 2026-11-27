#!/usr/bin/env python3
"""Explicit finite-budget RSI/PPO training launcher. Never starts from import."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
HIST=Path('/home/ly/saferobot')
DEFAULT='training/releases/20261117_human_protection_rsi_pilot_v2/saferobot/training'
PARENT='training/logs/safety_recovery/natural_recovery_v3_gpu2048_20261116T152941Z/model_130.pt'

def build(args):
 archive=(REPO/'simulation/archive/saferobot').resolve()
 local_code=Path(args.code_root).resolve() if args.code_root else archive/DEFAULT
 if not (local_code/'safety_recovery/train.py').is_file():
  raise ValueError('Missing safety_recovery/train.py under --code-root')
 try: rel=local_code.relative_to(archive)
 except ValueError: raise ValueError('--code-root must be inside simulation/archive/saferobot (use new_experiment.py)')
 t=HIST/rel
 p=['--headless','--enable_cameras','--device','cuda:0','--physics_backend','gpu_readback',
 '--initialization','observable49','--num_envs',str(args.num_envs),'--iterations',str(args.iterations),
 '--save_interval',str(args.save_interval),'--fixed_difficulty','1','--physics_substeps','8',
 '--chair_max_joint_velocity','100','--position_first_support','--support_body_target_x','1.50',
 '--preserve_agile_nominal','--recovery_feedback','--bounded_arm_reference','--humanlike_support_orientation',
 '--smooth_support_release','--adaptive_support_recovery','--support_stand_hold','--rsi_mode',args.mode,
 '--experiment_family',args.family,'--initial_noise_std','.03','--learning_rate',str(args.learning_rate),
 '--ppo_schedule','adaptive','--desired_kl','.01','--seed',str(args.seed),
 '--snapshot',str(t/'safety_recovery/research/observable_reset_49s.json'),
 '--scene',str(t/'safety_recovery/assets/room_training_collision.usdc'),
 '--schedule',str(t/'safety_recovery/research/exogenous_schedule_49s.json'),
 '--output','/tmp/safe-rsi-output/run']
 mounts=['bwrap','--ro-bind','/','/','--proc','/proc','--dev-bind','/dev','/dev','--bind','/tmp','/tmp',
 '--tmpfs','/home','--dir',str(Path.home()),'--bind',str(Path.home()),str(Path.home()),
 '--dir','/home/ly','--dir',str(HIST),'--ro-bind',str(archive),str(HIST),
 '--dir','/home/ly/Isaac','--dir','/home/ly/Isaac/isaac-sim','--ro-bind',str(Path(args.isaac_sim).resolve()),'/home/ly/Isaac/isaac-sim',
 '--dir','/tmp/safe-rsi-output','--bind',str(Path(args.output).resolve()),'/tmp/safe-rsi-output']
 if args.resume or args.initialize_from:
  model=Path(args.resume or args.initialize_from).resolve()
  if not model.is_file(): raise ValueError(f'Checkpoint missing: {model}')
  mounts+=['--ro-bind',str(model),'/tmp/safe-rsi-model.pt']
  p+=['--resume' if args.resume else '--initialize_from','/tmp/safe-rsi-model.pt']
 else:
  model=archive/PARENT
  if not model.is_file():raise ValueError('Default parent missing; import the local data bundle first')
  if hashlib.sha256(model.read_bytes()).hexdigest()!='ab857ac9ab357dbad5392ce245a46e6739b14bb1e118d602bdfd71553e840a54':
   raise ValueError('Default common parent SHA256 mismatch')
  p+=['--initialize_from',str(HIST/PARENT)]
 lab=HIST/'training/vendor/IsaacLab';agile=HIST/'training/vendor/WBC-AGILE'
 paths=[t,agile,agile/'agile/algorithms/rsl_rl',*[lab/'source'/x for x in ['isaaclab','isaaclab_assets','isaaclab_tasks','isaaclab_rl','isaaclab_mimic','isaaclab_contrib']]]
 site=REPO/'.runtime/python_site'
 if site.exists():
  mounts+=['--ro-bind',str(site),'/tmp/safe-rsi-python-site'];paths.insert(0,Path('/tmp/safe-rsi-python-site'))
 for name,destination in [('data','/home/ly/Isaac/isaac-sim/kit/data'),('cache','/home/ly/Isaac/isaac-sim/kit/cache'),('var_tmp','/var/tmp')]:
  host=REPO/'.runtime/kit-cache'/name
  mounts+=['--bind',str(host),destination]
 mounts+=['--unsetenv','PYTHONEXE','--unsetenv','DISPLAY','--unsetenv','XAUTHORITY','--setenv','PYTHONUNBUFFERED','1','--setenv','PYTHONNOUSERSITE','1',
 '--setenv','PYTHONPATH',':'.join(map(str,paths)),'--setenv','ISAACLAB_PATH',str(lab),
 '--chdir',str(HIST)]
 # An inherited empty CUDA_VISIBLE_DEVICES would disable GPU discovery.
 if os.environ.get('CUDA_VISIBLE_DEVICES')=='':mounts+=['--unsetenv','CUDA_VISIBLE_DEVICES']
 return mounts+['/home/ly/Isaac/isaac-sim/python.sh',str(t/'safety_recovery/train.py'),*p]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--isaac-sim',default=os.environ.get('ISAAC_SIM_ROOT'))
 p.add_argument('--mode',choices=['iterative','off'],default='iterative')
 p.add_argument('--num-envs',type=int,default=2048);p.add_argument('--iterations',type=int,default=12)
 p.add_argument('--save-interval',type=int,default=4);p.add_argument('--seed',type=int,default=191)
 p.add_argument('--family',default='human_protection_rsi_pilot_v2')
 p.add_argument('--learning-rate',type=float,default=3e-5)
 g=p.add_mutually_exclusive_group();g.add_argument('--resume');g.add_argument('--initialize-from')
 p.add_argument('--code-root');p.add_argument('--output',required=True)
 p.add_argument('--dry-run',action='store_true',help='Show exact command/budget without starting Isaac or training')
 args=p.parse_args()
 if not args.isaac_sim:p.error('Set ISAAC_SIM_ROOT to an Isaac Sim 5.1 installation')
 if min(args.num_envs,args.iterations,args.save_interval)<1:p.error('Counts must be positive')
 try:cmd=build(args)
 except ValueError as e:p.error(str(e))
 receipt={'command':cmd,'mode':args.mode,'num_envs':args.num_envs,'iterations':args.iterations,
 'samples':args.num_envs*64*args.iterations,'optimizer_updates':40*args.iterations,
 'transfer':'strict_training_state_resume' if args.resume else 'actor_and_input_normalizer_only',
 'automatic_env_reduction':False,'training':not args.dry_run}
 if args.dry_run:print(json.dumps(receipt,indent=2));return
 if not shutil.which('bwrap'):p.error('Install bubblewrap first')
 if not (Path(args.isaac_sim)/'python.sh').is_file():p.error('Isaac Sim python.sh missing')
 out=Path(args.output).resolve()
 if out.exists():p.error('Output must be a new directory')
 for name in ('data','cache','var_tmp'):(REPO/'.runtime/kit-cache'/name).mkdir(parents=True,exist_ok=True)
 out.mkdir(parents=True);(out/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
 sys.exit(subprocess.call(cmd))
if __name__=='__main__':main()
