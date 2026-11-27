#!/usr/bin/env python3
"""Offline local input/source verification. Does not import torch or Isaac."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
VIDEO_SUFFIX={'.mp4','.m4v','.mov','.avi','.mkv','.webm','.mpeg','.mpg','.wmv','.flv','.ogv','.3gp','.ts','.mts','.m2ts'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local',action='store_true');p.add_argument('--downloads',action='store_true');p.add_argument('--source-only',action='store_true',help='Check the public source snapshot without the separately supplied project data');a=p.parse_args()
 errors=[];checked=0;archive=ROOT/'simulation/archive/saferobot'
 data=json.loads((ROOT/'manifests/local_data.json').read_text())['files']
 entries=[(archive/path,v['sha256']) for path,v in data.items() if not a.source_only or v.get('category')=='code']
 for v in json.loads((ROOT/'simulation/source_manifest.json').read_text())['files']:entries.append((archive/v['path'],v['sha256']))
 for v in json.loads((ROOT/'simulation/extra_sources.json').read_text())['files']:entries.append((archive/v['path'],v['sha256']))
 render=json.loads((ROOT/'configs/render_assets.json').read_text())
 items=render['files'] if 'files' in render else render
 if isinstance(items,dict):items=[dict(v,path=k) for k,v in items.items()]
 for v in ([] if a.source_only else items):
  name=v.get('path') or v.get('relative_path');entries.append((ROOT/name if str(name).startswith('presentation/') else ROOT/'presentation/assets'/name,v['sha256']))
 seen=set()
 for path,expected in entries:
  if path in seen or path.suffix.lower() in VIDEO_SUFFIX:continue
  seen.add(path);checked+=1
  if not path.is_file():errors.append({'path':str(path.relative_to(ROOT)),'error':'missing'})
  elif sha(path)!=expected:errors.append({'path':str(path.relative_to(ROOT)),'error':'SHA256 mismatch'})
 result=dict(status='PASS' if not errors else 'FAIL',scope='source' if a.source_only else 'source-and-project-data',checked=checked,errors=errors)
 print(json.dumps(result,indent=2))
 if a.downloads and subprocess.call([sys.executable,str(ROOT/'scripts/fetch_assets.py'),'--check']):return 1
 return int(bool(errors))
if __name__=='__main__':sys.exit(main())
