#!/usr/bin/env python3
"""Sequential native capture, fresh evidence preparation, and v6 composition."""
import argparse,subprocess,sys
from pathlib import Path
from prepare_media import KINDS,capture,prepare
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/reproduction');p.add_argument('--isaac-sim');p.add_argument('--archive',type=Path);p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 base=a.output.resolve();directories={k:base/'native'/k for k in KINDS}
 render_python=ROOT/'.venv-film/bin/python'
 render_python=str(render_python) if render_python.is_file() else sys.executable
 if not a.dry_run:
  subprocess.run([sys.executable,str(ROOT/'scripts/verify.py'),'--local'],check=True)
  preflight='import sys,shutil; sys.path.insert(0,'+repr(str(ROOT/'presentation'))+'); import core; core.font(24); core.font(24,True); assert shutil.which("ffmpeg") and shutil.which("ffprobe"), "Install ffmpeg"; print("Rendering dependencies verified")'
  subprocess.run([render_python,'-c',preflight],check=True)
 for k,directory in directories.items():
  cmd=[sys.executable,str(ROOT/'simulation/native.py'),k,'--output',str(directory)]
  for flag,value in [('--isaac-sim',a.isaac_sim),('--archive',a.archive)]:
   if value:cmd.extend([flag,str(value)])
  if a.dry_run:print('RUN',subprocess.list2cmdline(cmd));continue
  if a.resume and directory.exists():
   capture(directory,k);print('RESUME validated',k,flush=True);continue
  subprocess.run(cmd,check=True)
  capture(directory,k)
 assets=base/'media';film=base/'film'
 render_python=ROOT/'.venv-film/bin/python'
 render_python=str(render_python) if render_python.is_file() else sys.executable
 if a.dry_run:
  print('PREPARE fresh traces ->',assets);print('RENDER',subprocess.list2cmdline([render_python,str(ROOT/'presentation/render.py'),'--assets-dir',str(assets),'--output',str(film)]));return
 prepare(directories,assets)
 subprocess.run([render_python,str(ROOT/'presentation/render.py'),'--assets-dir',str(assets),'--output',str(film)],check=True)
if __name__=='__main__':
 try:main()
 except (ValueError,OSError,KeyError,subprocess.CalledProcessError) as e:sys.exit(f'Reproduction failed: {e}')
