"""Resume the pinned public MotionBricks model with verified HTTP byte ranges."""
from __future__ import annotations
import concurrent.futures
import hashlib
import os
from pathlib import Path
import shutil
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / 'training/vendor/MotionBricks'
COMMIT = '54fc563aeaaf819a753d72cc9fdc6713989cdd43'
MODEL_SHA256 = '79258d3613988b74ab84a530352ea600bbe78a1048584f059e231e44641cea16'
SIZE = 734253102
MODEL_REL = 'motionbricks/assets/onnx/unitree_g1/mmm_v6_g1_fp32.onnx'


def main():
    folder = ROOT / 'training/.motionbricks-downloads'
    folder.mkdir(exist_ok=True)
    prefix = folder / 'retained_git_lfs_prefix.bin'
    if not prefix.exists():
        candidates = list((REPO / '.git/lfs/incomplete').glob(MODEL_SHA256 + '*'))
        if candidates:shutil.copyfile(max(candidates, key=lambda p: p.stat().st_size), prefix)
        else:prefix.write_bytes(b'')
    start = prefix.stat().st_size
    if start > SIZE:raise ValueError('Unexpected retained prefix length')
    print(f'Reusing {start} existing bytes; downloading {SIZE-start} missing bytes with 8 range workers', flush=True)
    chunk = 8 * 1024 * 1024
    ranges = [(offset, min(SIZE - 1, offset + chunk - 1)) for offset in range(start, SIZE, chunk)]
    base = f'https://media.githubusercontent.com/media/NVlabs/motionbricks/{COMMIT}/{MODEL_REL}'
    def fetch(span):
        first, last = span
        path = folder / f'{first:012d}-{last:012d}.part'
        for attempt in range(5):
            have = path.stat().st_size if path.exists() else 0
            if have == last - first + 1:return path
            req = urllib.request.Request(base + f'?part={first}', headers={'Range': f'bytes={first+have}-{last}'})
            try:
                with urllib.request.urlopen(req, timeout=90) as response:
                    expected = f'bytes {first+have}-{last}/{SIZE}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError('Server did not honor the exact requested byte range')
                    with path.open('ab') as output:
                        while data := response.read(256 * 1024):output.write(data)
                if path.stat().st_size != last-first+1:raise ValueError('Incomplete range')
                print(f'Range completed {first}-{last}', flush=True)
                return path
            except Exception:
                if attempt == 4:raise
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError('unreachable')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(fetch, ranges))
    destination = REPO / MODEL_REL
    staging = destination.with_suffix('.onnx.downloaded')
    digest = hashlib.sha256()
    with staging.open('wb') as output:
        for path in [prefix] + parts:
            with path.open('rb') as stream:
                while data := stream.read(1024 * 1024):
                    digest.update(data);output.write(data)
    if staging.stat().st_size != SIZE or digest.hexdigest() != MODEL_SHA256:
        raise ValueError('Pinned Git LFS model size or SHA256 mismatch')
    os.replace(staging, destination)
    print(f'Model verified SHA256={digest.hexdigest()} size={SIZE}', flush=True)


if __name__ == '__main__':main()
