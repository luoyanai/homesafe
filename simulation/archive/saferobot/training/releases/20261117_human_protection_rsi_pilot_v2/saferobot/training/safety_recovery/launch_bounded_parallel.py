"""One finite safety PPO batch; resource-only environment-count fallback.

No automatic success claim, old-training restart, or unbounded retry loop.
The immutable training entry and all attempts are retained for comparison.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/home/ly/saferobot')
POINTER = ROOT / 'training/CURRENT_SAFETY_RECOVERY_RUN.json'


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def memory():
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value, *_ = line.split()
        values[key.rstrip(':')] = int(value)
    return dict(available_GiB=values['MemAvailable'] / 1048576,
                swap_used_GiB=(values['SwapTotal']-values['SwapFree']) / 1048576)


def stop_group(pid):
    # Kit may outlive its shell wrapper; signal the whole dedicated group.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--iterations', type=int, default=20)
    args = parser.parse_args()
    bundle = Path(args.bundle).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    previous = json.loads(POINTER.read_text()) if POINTER.exists() else {}
    write(output / 'previous_pointer.json', previous)
    state = dict(status='starting_finite_parallel_batch', scheduler_pid=os.getpid(),
                 attempts=[], training_bundle=str(bundle), iterations=args.iterations,
                 scope='new human-protective safety policy only; old delivery training stays stopped',
                 initial_state='observable49 cold state with verified native render synchronization; not full PhysX checkpoint',
                 comparison='baseline and safety must use this same initialization and floor schedule',
                 active_training=False, full_safe_recovery_achieved=False,
                 independent_safety_success_rate=None, previous_actual_checkpoint=previous.get('latest_actual_safety_checkpoint'),
                 control='corrected table support geometry; command-continuity candidate disabled after worse contact outcomes',
                 updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    env = os.environ.copy()
    for name in ('DISPLAY', 'XAUTHORITY'):
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    for count in (4096, 2048, 1024, 512):
        run = output / f'gpu{count}'
        cmd = [str(bundle/'run_python.sh'), str(bundle/'safety_recovery/train.py'),
               '--headless', '--enable_cameras', '--device', 'cuda:0',
               '--physics_backend', 'gpu_readback', '--initialization', 'observable49',
               '--num_envs', str(count), '--iterations', str(args.iterations),
               '--save_interval', '5', '--output', str(run),
               '--snapshot', str(bundle/'safety_recovery/research/observable_reset_49s.json'),
               '--scene', str(bundle/'safety_recovery/assets/room_training_collision.usdc'),
               '--schedule', str(bundle/'safety_recovery/research/exogenous_schedule_49s.json')]
        log = output / f'gpu{count}.log'
        baseline_swap = memory()['swap_used_GiB']
        with log.open('w') as stream:
            process = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        attempt = dict(pid=process.pid, num_envs=count, command=cmd, output=str(run), log=str(log),
                       status='initializing', minimum_available_GiB=memory()['available_GiB'])
        state['attempts'].append(attempt)
        state.update(pid=process.pid, num_envs=count, run=str(run), log=str(log), command=cmd)
        resource_stop = False
        while process.poll() is None:
            m = memory()
            attempt['minimum_available_GiB'] = min(attempt['minimum_available_GiB'], m['available_GiB'])
            attempt['last_memory'] = m
            if m['available_GiB'] < 6 or m['swap_used_GiB']-baseline_swap > 1:
                attempt.update(status='stopped_measured_host_memory_pressure', resource_evidence=m)
                stop_group(process.pid)
                resource_stop = True
                break
            index = run/'checkpoint_index.jsonl'
            if index.exists():
                try:
                    records = [json.loads(line) for line in index.read_text().splitlines()]
                    last = records[-1]
                    state['last_checkpoint'] = last
                    state['active_training'] = last['cumulative_optimizer_updates'] > 0
                    attempt['status'] = 'training' if state['active_training'] else 'collecting_first_rollout'
                except (ValueError, IndexError):
                    pass
            state['status'] = attempt['status']
            state['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            write(output/'state.json', state)
            write(POINTER, state)
            time.sleep(5)
        process.wait()
        attempt['exit_code'] = process.returncode
        report_file = run/'run_report.json'
        report={}
        if report_file.exists():
            report = json.loads(report_file.read_text())
            attempt['run_report'] = str(report_file)
            attempt['reported_status']=report.get('status')
            attempt['reported_error']=report.get('error')
            attempt['optimizer_health'] = report.get('optimizer_health')
            attempt['episode_statistics'] = report.get('episode_statistics')
        text = log.read_text(errors='replace')[-24000:]
        oom = ('out of memory' in text.lower() or 'Failed to allocate' in text)
        state['active_training'] = False
        state['pid'] = None
        completed=(process.returncode==0 and report.get('status')=='completed')
        if resource_stop or (not completed and oom):
            attempt['resource_only_fallback'] = True
            state['status'] = 'reducing_environments_due_to_measured_resource_failure'
            write(output/'state.json', state); write(POINTER, state)
            continue
        state['status'] = 'finite_batch_completed_needs_independent_evaluation' if completed else 'stopped_nonresource_failure'
        write(output/'state.json', state); write(POINTER, state)
        return 0 if completed else 1
    state['status'] = 'blocked_resource_limits_all_allowed_sizes'
    write(output/'state.json', state); write(POINTER, state)
    return 1


if __name__ == '__main__':
    sys.exit(main())
