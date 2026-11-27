#!/usr/bin/env python3
"""Run frozen native physics/inference with historical paths in a mount namespace."""
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
HIST=Path('/home/ly/saferobot')
REL='training/releases/{}/saferobot/training'
V2=HIST/REL.format('20261117_human_protection_rsi_pilot_v2')
V5=HIST/REL.format('20261117_human_protection_boundary_eval_v5')
OLD=HIST/REL.format('20261112_loaded_walk_v8_upper593_adapt')
SHA='08b92b35171352848e2fa8e6bbba875237da36b9a16d7ecf6400201f6818cf93'
def command(kind):
 if kind=='intro':return V2,[str(HIST/'training/demo/human_first_v6/native_intro/capture_v2/capture_intro.py')]
 if kind=='original':
  cmd=json.loads((HERE/'original_launch.json').read_text())['command'][1:]
  cmd[cmd.index('--output_dir')+1]='/tmp/safe-rsi-output'
  return OLD,cmd
 checkpoint=HIST/'training/logs/safety_comparison/20261117_paired_rsi_pilot_v1/gpu2048_v2_iterative/model_final.pt'
 return V2,[str(HIST/'training/demo/native_hd_v2/run_trial_hd.py'),'--checkpoint',str(checkpoint),'--checkpoint_sha256',SHA,'--training_code_root',str(V2),'--output','/tmp/safe-rsi-output','--case','test_strength100','--label','Balance only' if kind=='baseline' else 'Selected protective policy','--mode','balance_only' if kind=='baseline' else 'actor','--physics_solver','cpu','--video','--visual_scene',str(V5/'safety_recovery/assets/room_eval_visual.usdc'),'--visual_audit',str(V5/'safety_recovery/assets/room_eval_visual.audit.json')]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('kind',choices=['intro','original','baseline','rsi'])
 p.add_argument('--isaac-sim',default=os.environ.get('ISAAC_SIM_ROOT'))
 p.add_argument('--archive',type=Path,default=HERE/'archive/saferobot')
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--print-command',action='store_true',help='Print without starting Kit')
 p.add_argument('--steps',type=int,help='Original-task startup check only; omit to run its full recorded budget')
 args=p.parse_args()
 if not args.isaac_sim:p.error('Set ISAAC_SIM_ROOT or --isaac-sim to Isaac Sim 5.1 installation')
 isaac=Path(args.isaac_sim).resolve();archive=args.archive.resolve();output=args.output.resolve()
 training,cmd=command(args.kind)
 if args.steps is not None:
  if args.kind!='original' or args.steps<1:p.error('--steps is a positive original-task startup-check option')
  cmd[cmd.index('--steps')+1]=str(args.steps)
 vendor=training/'vendor';lab=vendor/'IsaacLab';agile=vendor/'WBC-AGILE'
 paths=[training,agile,agile/'agile/algorithms/rsl_rl',HERE.parent/'.runtime/python_site',*[lab/'source'/x for x in ['isaaclab','isaaclab_assets','isaaclab_tasks','isaaclab_rl','isaaclab_mimic','isaaclab_contrib']]]
 # Keep byte-for-byte archive untouched. Only designated output mounts are writable.
 mounts=['bwrap','--ro-bind','/','/','--proc','/proc','--dev-bind','/dev','/dev','--bind','/tmp','/tmp','--tmpfs','/home','--dir',str(Path.home()),'--bind',str(Path.home()),str(Path.home()),'--dir','/home/ly','--dir',str(HIST),'--ro-bind',str(archive),str(HIST),'--dir','/home/ly/Isaac','--dir','/home/ly/Isaac/isaac-sim','--ro-bind',str(isaac),'/home/ly/Isaac/isaac-sim','--dir','/tmp/safe-rsi-output','--bind',str(output),'/tmp/safe-rsi-output']
 # Intro mkdir(exist_ok=False) cannot target an existing bind mount. Hook only
 # its OUT constant to a new child; original source bytes and hash stay intact.
 if args.kind=='intro':
  entry=cmd[0]
  cmd=['-c',"import runpy; from pathlib import Path; m=runpy.run_path("+repr(entry)+",run_name='safe_rsi_intro'); m['main'].__globals__['OUT']=Path('/tmp/safe-rsi-output/capture'); m['main']()"]
 cache=HERE.parent/'.runtime/kit-cache'
 for name,destination in [('data','/home/ly/Isaac/isaac-sim/kit/data'),('cache','/home/ly/Isaac/isaac-sim/kit/cache'),('var_tmp','/var/tmp')]:
  host=cache/name
  if not args.print_command:host.mkdir(parents=True,exist_ok=True)
  mounts+=['--bind',str(host),destination]
 env=['--unsetenv','PYTHONEXE','--unsetenv','DISPLAY','--unsetenv','XAUTHORITY','--setenv','ISAACLAB_PATH',str(lab),'--setenv','PYTHONUNBUFFERED','1','--setenv','PYTHONNOUSERSITE','1','--setenv','PYTHONPATH',':'.join(map(str,paths)),'--chdir',str(HIST)]
 full=mounts+env+['/home/ly/Isaac/isaac-sim/python.sh',*cmd]
 if args.kind!='intro':
  idx=full.index('--output_dir' if args.kind=='original' else '--output');full[idx+1]='/tmp/safe-rsi-output/capture'
 if args.print_command:print(json.dumps({'command':full,'native_physics':True,'training':False},indent=2));return
 if not shutil.which('bwrap'):p.error('bubblewrap is required (Ubuntu: sudo apt install bubblewrap)')
 if output.exists():p.error('Output must be a new directory')
 if not (isaac/'python.sh').is_file():p.error('Isaac Sim python.sh missing')
 output.mkdir(parents=True)
 (output/'launch.json').write_text(json.dumps({'command':full,'source_archive':str(archive),'training':False,'mode':args.kind},indent=2)+'\n')
 sys.exit(subprocess.call(full))
if __name__=='__main__':main()
