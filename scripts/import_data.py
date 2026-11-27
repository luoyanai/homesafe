#!/usr/bin/env python3
"""Import a colleague's project-data archive. Reject links and path traversal."""
import argparse,os,shutil,subprocess,sys,tarfile,tempfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);a=p.parse_args()
 count=0
 with tarfile.open(a.archive,'r:gz') as archive:
  for item in archive:
   parts=PurePosixPath(item.name)
   if item.isdir():continue
   if not item.isfile() or parts.is_absolute() or '..' in parts.parts:raise SystemExit('Unsafe archive member: '+item.name)
   if not (item.name.startswith('presentation/assets/') or item.name.startswith('simulation/archive/saferobot/')):raise SystemExit('Unexpected data member: '+item.name)
   dest=ROOT/item.name
   if not dest.resolve().is_relative_to(ROOT.resolve()):raise SystemExit('Symlink escape: '+item.name)
   dest.parent.mkdir(parents=True,exist_ok=True)
   with archive.extractfile(item) as src,tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as out:
    temp=Path(out.name);shutil.copyfileobj(src,out)
   os.chmod(temp,0o644);temp.replace(dest);count+=1
 print(f'Imported {count} data files; checking project integrity.')
 sys.exit(subprocess.call([sys.executable,str(ROOT/'scripts/verify.py'),'--local']))
if __name__=='__main__':main()
