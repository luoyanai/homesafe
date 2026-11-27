#!/usr/bin/env python3
"""Fetch pinned external dependencies. Default is dry run; --check is offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def destination(rel):
    path = ROOT / rel
    # Vendor directory symlinks may resolve within the sparse archive only.
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(f'Unsafe destination: {rel}')
    return path

def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', default='all', help='Comma separated vendors,teacher,g1,people,textures,hdr; default all')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fetch', action='store_true', help='Download missing files and clone pinned repositories')
    mode.add_argument('--check', action='store_true', help='Check local hashes and commits, without network')
    mode.add_argument('--dry-run', action='store_true', help='Print plan without changes (default)')
    args = parser.parse_args()
    data = json.loads((ROOT / 'manifests/downloads.json').read_text())
    groups = set(data['groups']) if args.groups == 'all' else set(args.groups.split(','))
    if groups - set(data['groups']):
        parser.error('Unknown groups: ' + ','.join(sorted(groups - set(data['groups']))))
    failures = []
    for item in data['vendors']:
        if item['group'] not in groups:
            continue
        path = destination(item['path'])
        try:
            if not args.fetch and not args.check:
                print(f"CLONE {item['url']} @ {item['commit']} -> {item['path']}")
                continue
            if path.exists() and not (path / '.git').exists():
                raise ValueError('Directory exists without git metadata; fetch vendors before file groups. Move this cache aside, then rerun --fetch --groups vendors.')
            if not path.exists() and args.fetch:
                path.parent.mkdir(parents=True, exist_ok=True)
                if item.get('metadata_only'):
                    # Preserve the actual upstream commit, without downloading unused models or a working tree.
                    subprocess.run(['git', 'init', str(path)], check=True)
                    subprocess.run(['git', '-C', str(path), 'remote', 'add', 'origin', item['url']], check=True)
                    subprocess.run(['git', '-C', str(path), 'fetch', '--depth=1', '--filter=blob:none', 'origin', item['commit']], check=True)
                    subprocess.run(['git', '-C', str(path), 'update-ref', '--no-deref', 'HEAD', item['commit']], check=True)
                else:
                    subprocess.run(['git', 'clone', '--no-checkout', item['url'], str(path)], env={**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}, check=True)
                    subprocess.run(['git', '-C', str(path), 'checkout', '--detach', item['commit']], env={**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}, check=True)
            if git(path, 'rev-parse', 'HEAD') != item['commit']:
                raise ValueError('Commit mismatch; existing checkout left untouched')
            print('OK vendor ' + item['path'])
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            failures.append(f"{item['path']}: {exc}")
    for item in data['files']:
        if item['group'] not in groups:
            continue
        path = destination(item['path'])
        try:
            if not args.fetch and not args.check:
                print(f"GET [{item['group']}] {item['bytes']} bytes {item['url']} -> {item['path']}")
                continue
            if path.is_file() and path.stat().st_size == item['bytes'] and digest(path) == item['sha256']:
                print('OK ' + item['path'])
                continue
            if not args.fetch:
                raise ValueError('Missing file or size/SHA256 mismatch')
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                    temp = Path(output.name)
                    request = urllib.request.Request(item['url'], headers={'User-Agent': 'SAFE-RSI-reproduction/1.0'})
                    with urllib.request.urlopen(request, timeout=90) as response:
                        for chunk in iter(lambda: response.read(1024 * 1024), b''):
                            output.write(chunk)
                if temp.stat().st_size != item['bytes'] or digest(temp) != item['sha256']:
                    raise ValueError('Downloaded size/SHA256 mismatch; destination preserved')
                temp.replace(path)
                print('FETCHED ' + item['path'])
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        except Exception as exc:
            failures.append(f"{item['path']}: {exc}")
    for failure in failures:
        print('ERROR ' + failure, file=sys.stderr)
    return int(bool(failures))

if __name__ == '__main__':
    sys.exit(main())
