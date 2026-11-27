#!/usr/bin/env python3
"""Verify archived source and pinned native inputs without importing Isaac or torch."""
import argparse,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,default=HERE/'archive/saferobot');a=p.parse_args();errors=[];checked=0
 entries=json.loads((HERE/'source_manifest.json').read_text())['files']
 entries += [{'path':v['relative_path'],'sha256':v['sha256']} for v in json.loads((HERE/'required_assets.json').read_text())['files'].values() if v['relative_path']]
 for e in entries:
  f=a.archive/e['path'];checked+=1
  if not f.is_file():errors.append({'path':e['path'],'error':'missing'})
  elif sha(f)!=e['sha256']:errors.append({'path':e['path'],'error':'SHA mismatch'})
 print(json.dumps({'checked':checked,'errors':errors,'status':'PASS' if not errors else 'FAIL'},indent=2));return bool(errors)
if __name__=='__main__':sys.exit(main())
