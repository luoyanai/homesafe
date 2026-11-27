"""Actual pinned MotionBricks ONNX inference, without its GPU demo stack.

The numpy adapter follows the official G1 alignment, boundary trimming, root
filter and endpoint correction. Every raw model input/output is retained.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

COMMIT = '54fc563aeaaf819a753d72cc9fdc6713989cdd43'
MODEL_SHA256 = '79258d3613988b74ab84a530352ea600bbe78a1048584f059e231e44641cea16'
ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / 'training/vendor/MotionBricks'
MODEL = REPO / 'motionbricks/assets/onnx/unitree_g1/mmm_v6_g1_fp32.onnx'
ROOT_FILTER = np.array([-.0465, .0639, .2827, .3998, .2827, .0639, -.0465])


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while data := stream.read(1024 * 1024):digest.update(data)
    return digest.hexdigest()


def yaw_from_xyzw(quaternion):
    matrix = Rotation.from_quat(quaternion).as_matrix()
    return np.arctan2(matrix[..., 1, 0], matrix[..., 0, 0])


def scale_rotation(rotation, weights):
    return Rotation.from_rotvec(np.asarray(weights)[..., None] * rotation.as_rotvec())


def fade(value):
    t = np.clip(value, 0., 1.)
    return np.where(t < .5, 1. - 2. * t * t, 2. * (1.-t)**2)


class MotionBricksCPU:
    def __init__(self, directory, threads=4, artifact_root=None):
        import onnxruntime as ort
        actual = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != COMMIT:raise ValueError('MotionBricks repository commit differs from pinned source')
        digest = sha256(MODEL)
        if digest != MODEL_SHA256:raise ValueError('Official MotionBricks FP32 ONNX is incomplete or has the wrong SHA256')
        self.directory = Path(directory).resolve()
        self.artifact_root = Path(artifact_root).resolve() if artifact_root is not None else self.directory.parent
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model_contract = json.loads((MODEL.parent / 'unitree_g1_n1.json').read_text())
        self.joint_names = self.model_contract['joint_names']
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        ort.set_seed(42)
        started = time.monotonic()
        self.session = ort.InferenceSession(str(MODEL), sess_options=options, providers=['CPUExecutionProvider'])
        self.records = []
        self.metadata = dict(backend='motionbricks_onnxruntime_cpu', repository_url='https://github.com/NVlabs/motionbricks',
            repository_commit=actual, model_files=[dict(path=str(MODEL), sha256=digest, size_bytes=MODEL.stat().st_size)],
            runtime='onnxruntime', runtime_version=ort.__version__, execution_providers=self.session.get_providers(),
            intra_op_threads=threads, session_load_seconds=time.monotonic()-started,
            input_specs=[dict(name=x.name,shape=x.shape,type=x.type) for x in self.session.get_inputs()],
            output_specs=[dict(name=x.name,shape=x.shape,type=x.type) for x in self.session.get_outputs()],
            output_fps=30., resampled_fps=50., raw_input_files=[], raw_output_files=[], generated_frame_count=0)
        print('MotionBricks CPU session ready', json.dumps(self.metadata), flush=True)

    def generate(self, context_world, targets_world, name, tokens=16):
        context = np.asarray(context_world, dtype=np.float32)
        targets = np.asarray(targets_world, dtype=np.float32)
        if context.shape != (4,36) or targets.ndim != 2 or targets.shape[1] != 36 or not 1<=len(targets)<=4:
            raise ValueError('G1 model requires context[4,36] and target[1..4,36]')
        target_count = len(targets)
        targets = np.concatenate((targets, np.repeat(targets[-1:],4-target_count,axis=0)))
        anchor = context[-1,:3].astype(float).copy();anchor[2]=0.
        yaw = float(yaw_from_xyzw(context[-1,3:7]))
        alignment = Rotation.from_euler('z',yaw)
        def encode(poses):
            result = poses.copy()
            result[:,:3] = alignment.inv().apply(poses[:,:3]-anchor)
            result[:,3:7] = (alignment.inv()*Rotation.from_quat(poses[:,3:7])).as_quat()
            return result[None].astype(np.float32)
        global_mask = np.zeros((1,8),np.int32);global_mask[:,:4+target_count]=1
        local_mask = global_mask.copy();local_mask[:,3]=0;local_mask[:,3+target_count]=0
        allowed = np.zeros((1,11),np.int32);allowed[:,tokens-6]=1
        inputs = dict(context_qpos=encode(context),target_qpos=encode(targets),
            has_global_root_values=global_mask,has_local_root_values=local_mask,
            has_local_poses=global_mask.copy(),allowed_pred_num_tokens=allowed)
        index = len(self.records)
        input_path = self.directory / f'{index:03d}_{name}_inputs.npz'
        output_path = self.directory / f'{index:03d}_{name}_outputs.npz'
        np.savez_compressed(input_path,**inputs,context_world_qpos=context,target_world_qpos=targets)
        print(f'MotionBricks inference {index} {name} started',flush=True)
        started = time.monotonic()
        result = dict(zip([x.name for x in self.session.get_outputs()],self.session.run(None,inputs)))
        seconds = time.monotonic()-started
        np.savez_compressed(output_path,**result)
        count = int(result['pred_num_tokens'][0])
        if count != tokens:raise RuntimeError(f'Model selected {count} outside the requested allowed token mask')
        raw = result['pred_qpos'][0,:count*4].astype(float)
        contacts = result['pred_foot_contacts'][0,3:count*4-3].copy()
        if not np.isfinite(raw).all():raise RuntimeError('Actual ONNX output contains nonfinite poses')
        # The official engine discards 3 context/target boundary frames per end.
        output = raw[3:-3].copy()
        for frame in range(len(output)):
            source = np.clip(np.arange(frame,frame+7),0,len(raw)-1)
            output[frame,:3] = (raw[source,:3]*ROOT_FILTER[:,None]).sum(axis=0)
        output[:,:3] = alignment.apply(output[:,:3])+anchor
        output[:,3:7] = (alignment*Rotation.from_quat(output[:,3:7])).as_quat()
        # Same endpoint correction as official unitree_g1/kernels.py.
        w = np.linspace(0.,1.,len(output))
        output[:,:3] += (context[-1,:3]-output[0,:3])*(1-w[:,None]) + (targets[0,:3]-output[-1,:3])*w[:,None]
        rotations = Rotation.from_quat(output[:,3:7])
        start_delta = rotations[0].inv()*Rotation.from_quat(context[-1,3:7])
        end_delta = rotations[-1].inv()*Rotation.from_quat(targets[0,3:7])
        output[:,3:7] = (rotations*scale_rotation(start_delta,1-w)*scale_rotation(end_delta,w)).as_quat()
        window = min(9.,.5*(len(output)-1))
        output[:,7:] += ((context[-1,7:]-output[0,7:])*fade(np.arange(len(output))/window)[:,None]
                          +(targets[0,7:]-output[-1,7:])*fade(np.arange(len(output)-1,-1,-1)/window)[:,None])
        info = dict(name=name,index=index,inference_seconds=seconds,raw_frame_count=len(raw),valid_frame_count=len(output),
            input_file=input_path.relative_to(self.artifact_root).as_posix(),input_sha256=sha256(input_path),
            output_file=output_path.relative_to(self.artifact_root).as_posix(),output_sha256=sha256(output_path),
            trimming='3 boundary frames at each end',root_filter=ROOT_FILTER.tolist(),
            endpoint_correction='Numpy translation of official alignment/filter/endpoint logic; derived, raw output retained')
        self.records.append(info)
        self.metadata['raw_input_files'].append(dict(path=info['input_file'],sha256=info['input_sha256']))
        self.metadata['raw_output_files'].append(dict(path=info['output_file'],sha256=info['output_sha256'],generated_frame_count=len(raw)))
        self.metadata['generated_frame_count'] += len(raw)
        (self.directory/'inference_manifest.json').write_text(json.dumps(dict(**self.metadata,requests=self.records),indent=2)+'\n')
        print(f'MotionBricks inference {index} completed {seconds:.2f}s, {len(output)} corrected frames',flush=True)
        return output.astype(np.float32),np.clip(contacts,0,1),info
