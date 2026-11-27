"""Encode actual renderer frames with matching physical-state sidecars.

This module never steps a simulator or draws a reconstructed/animated scene.
The caller must provide the RGB result of the live Isaac env.render().
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def json_value(value):
    if isinstance(value, np.ndarray):return value.tolist()
    if isinstance(value, np.generic):return value.item()
    if isinstance(value, dict):return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):return [json_value(item) for item in value]
    return value


class RenderMediaRecorder:
    def __init__(self, directory, control_dt, video=False, every=1, capture_success=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.video_enabled = bool(video)
        self.capture_success = bool(capture_success or video)
        self.every = int(every)
        if self.every < 1 or control_dt <= 0:raise ValueError('Invalid render recording interval')
        self.fps = 1. / (float(control_dt) * self.every)
        self.video_path = self.directory / 'physical_teacher.mp4'
        self.sidecar_path = self.directory / 'render_frames.jsonl'
        self.success_path = self.directory / 'task_success.png'
        self.writer = None
        self.sidecar = None
        self.frames = 0
        self.captures = 0
        self.size = None
        self.success_step = None

    def needs_frame(self, step, success=False):
        return (self.video_enabled and (step % self.every == 0 or success)) or (self.capture_success and success)

    def capture(self, rgb_frame, record, success=False):
        if not self.needs_frame(record['step'], success):return
        frame = np.asarray(rgb_frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError('Expected the actual Isaac uint8 HxWx3 RGB render; no fallback frame is generated')
        height, width = frame.shape[:2]
        size = (width, height)
        if self.size is not None and size != self.size:raise ValueError('Renderer resolution changed during recording')
        self.size = size
        video_index = None
        if self.video_enabled:
            if self.writer is None:
                import imageio_ffmpeg
                self.writer = imageio_ffmpeg.write_frames(str(self.video_path), size,
                    fps=self.fps, codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                    macro_block_size=2, ffmpeg_log_level='error', output_params=['-crf', '20'])
                self.writer.send(None)
            self.writer.send(np.ascontiguousarray(frame).tobytes())
            video_index = self.frames
            self.frames += 1
        state_keys = ('step', 'time_s', 'phase', 'holding', 'root_state_w', 'joint_pos', 'joint_vel',
                      'all_motor_target_rad', 'lower_motor_target_rad', 'lower_policy_raw_action',
                      'actual_lower_base_command',
                      'bottle_pose_w', 'bottle_lin_vel_w', 'bottle_ang_vel_w', 'grasp_flags',
                      'table_support', 'assigned_finger_forces_w', 'controller_grasp_offsets_palm_m',
                      'palm_pose_w', 'palm_orientation_error_degrees', 'joint_servo_bias_rad',
                      'runtime_task_condition', 'runtime_task_success_stable_s', 'runtime_success_triggered')
        state = {key: record[key] for key in state_keys if key in record}
        state.update(capture_index=self.captures, video_frame_index=video_index,
                     image_source='live Isaac env.render rgb_array',
                     controller_role='physical teacher: frozen AGILE legs and model-based contact-feedback arms',
                     learned_upper_policy=False, success_at_this_frame=bool(success))
        if success and self.capture_success:
            from PIL import Image
            Image.fromarray(frame).save(self.success_path)
            self.success_step = int(record['step'])
            state['success_image'] = str(self.success_path)
            self.success_path.with_suffix('.json').write_text(json.dumps(json_value(state), indent=2) + '\n')
        if self.sidecar is None:self.sidecar = self.sidecar_path.open('w')
        self.sidecar.write(json.dumps(json_value(state), separators=(',', ':')) + '\n')
        self.sidecar.flush()
        self.captures += 1

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        if self.sidecar is not None:
            self.sidecar.close()
            self.sidecar = None

    def summary(self):
        files = [path for path in (self.video_path, self.sidecar_path, self.success_path,
                                   self.success_path.with_suffix('.json')) if path.exists()]
        return dict(source='live Isaac env.render rgb_array; physical teacher subskill, not a learned-policy evaluation',
                    video_frames=self.frames, render_captures=self.captures, video_fps=self.fps,
                    sample_every_control_steps=self.every, image_size_pixels=self.size,
                    success_capture_step=self.success_step,
                    files={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
