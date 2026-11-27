#!/usr/bin/env python3
"""Create an editable family without changing the pinned film source."""
from pathlib import Path
import argparse,hashlib,json,re,shutil
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('name');a=p.parse_args()
 if not re.fullmatch(r'[a-z][a-z0-9_]{2,63}',a.name):p.error('Use lowercase letters, digits and underscores (3–64 chars)')
 base=ROOT/'simulation/archive/saferobot/training/releases'
 src=base/'20261117_human_protection_rsi_pilot_v2/saferobot/training'
 dst=base/('dev_'+a.name)/'saferobot/training'
 if dst.exists():p.error('Family already exists; choose a new name')
 shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc','vendor','logs','.venv'))
 (dst/'vendor').symlink_to('../../../../vendor',target_is_directory=True)
 # course_data resolves measured route inputs from the sibling project root.
 shutil.copytree(src.parent/'completed_scene',dst.parent/'completed_scene',symlinks=False)
 for module in src.parent.glob('*.py'):
  shutil.copy2(module,dst.parent/module.name)
 for f in dst.rglob('*'):
  if f.is_file() and not f.is_symlink() and 'vendor' not in f.parts:
   f.chmod(f.stat().st_mode | 0o200)
 m={str(f.relative_to(dst)):hashlib.sha256(f.read_bytes()).hexdigest() for f in dst.rglob('*') if f.is_file() and 'vendor' not in f.parts}
 (dst.parent.parent/'DEVELOPMENT_ORIGIN.json').write_text(json.dumps({'family':a.name,'parent':'20261117_human_protection_rsi_pilot_v2','initial_files':m,'modified':False},indent=2)+'\n')
 print(f'Editable code: {dst}\nTrain with --code-root {dst} --family {a.name}')
 print('Control/observation/reward changes require a NEW run. Strict resume rejects mismatched source/metadata.')
if __name__=='__main__':main()
