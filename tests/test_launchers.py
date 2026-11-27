"""CPU-only launcher contracts. Never invokes bubblewrap, Isaac, Kit, or training."""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.launch = load('safe_rsi_launch_test', ROOT / 'training/train.py')
        self.launch.REPO = self.root
        self.archive = self.root / 'simulation/archive/saferobot'
        self.code = self.archive / self.launch.DEFAULT
        (self.code / 'safety_recovery').mkdir(parents=True)
        (self.code / 'safety_recovery/train.py').write_text('# fixture only\n')
        self.parent = self.root / 'parent.pt'
        self.parent.write_bytes(b'opaque checkpoint fixture')

    def args(self, **updates):
        values = dict(code_root=None, isaac_sim=str(self.root / 'isaac'),
                      output=str(self.root / 'output'), resume=None,
                      initialize_from=str(self.parent), num_envs=2048,
                      iterations=12, save_interval=4, mode='iterative',
                      family='human_protection_rsi_pilot_v2', learning_rate=3e-5, seed=191)
        values.update(updates)
        return argparse.Namespace(**values)

    def command_value(self, command, key):
        return command[command.index(key) + 1]

    def test_phase1_and_off_command_contract(self):
        for mode in ('iterative', 'off'):
            command = self.launch.build(self.args(mode=mode))
            self.assertEqual(command[0], 'bwrap')
            self.assertEqual(self.command_value(command, '--rsi_mode'), mode)
            self.assertEqual(self.command_value(command, '--num_envs'), '2048')
            self.assertEqual(self.command_value(command, '--iterations'), '12')
            self.assertEqual(self.command_value(command, '--physics_backend'), 'gpu_readback')
            self.assertEqual(self.command_value(command, '--output'), '/tmp/safe-rsi-output/run')
            self.assertEqual(command.count('--initialize_from'), 1)
            self.assertNotIn('--resume', command)
            self.assertIn(str(self.archive), command)
            self.assertIn(str(self.launch.HIST / self.launch.DEFAULT / 'safety_recovery/train.py'), command)

    def test_resume_has_single_transfer_and_readonly_checkpoint_mount(self):
        command = self.launch.build(self.args(resume=str(self.parent), initialize_from=None))
        self.assertEqual(command.count('--resume'), 1)
        self.assertNotIn('--initialize_from', command)
        self.assertEqual(self.command_value(command, '--resume'), '/tmp/safe-rsi-model.pt')
        index = command.index(str(self.parent))
        self.assertEqual(command[index - 1:index + 2],
                         ['--ro-bind', str(self.parent), '/tmp/safe-rsi-model.pt'])

    def test_invalid_code_and_missing_explicit_checkpoint(self):
        with self.assertRaisesRegex(ValueError, 'Missing safety_recovery'):
            self.launch.build(self.args(code_root=str(self.root / 'absent')))
        outside = self.root / 'outside'
        (outside / 'safety_recovery').mkdir(parents=True)
        (outside / 'safety_recovery/train.py').touch()
        with self.assertRaisesRegex(ValueError, 'must be inside'):
            self.launch.build(self.args(code_root=str(outside)))
        with self.assertRaisesRegex(ValueError, 'Checkpoint missing'):
            self.launch.build(self.args(initialize_from=str(self.root / 'missing.pt')))

    def test_default_parent_missing_or_corrupt_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Default parent missing'):
            self.launch.build(self.args(initialize_from=None))
        default = self.archive / self.launch.PARENT
        default.parent.mkdir(parents=True)
        default.write_bytes(b'corrupt checkpoint')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            self.launch.build(self.args(initialize_from=None))

    def test_dry_run_reports_budget_and_writes_nothing(self):
        out = self.root / 'must-not-be-created'
        argv = ['train.py', '--isaac-sim', str(self.root / 'isaac'),
                '--initialize-from', str(self.parent), '--output', str(out), '--dry-run']
        capture = io.StringIO()
        with patch('sys.argv', argv), patch.object(self.launch.subprocess, 'call') as call:
            with contextlib.redirect_stdout(capture):
                self.launch.main()
        report = json.loads(capture.getvalue())
        self.assertEqual(report['samples'], 1572864)
        self.assertEqual(report['optimizer_updates'], 480)
        self.assertFalse(report['training'])
        self.assertFalse(out.exists())
        call.assert_not_called()

    def test_transfer_options_mutually_exclusive(self):
        argv = ['train.py', '--isaac-sim', '/unused', '--output', '/unused',
                '--resume', 'one', '--initialize-from', 'two', '--dry-run']
        with patch('sys.argv', argv), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                self.launch.main()
        self.assertEqual(error.exception.code, 2)

    def test_new_experiment_uses_shared_vendor_and_preserves_source(self):
        module = load('safe_rsi_new_test', ROOT / 'training/new_experiment.py')
        module.ROOT = self.root
        vendor = self.archive / 'training/vendor'
        vendor.mkdir(parents=True)
        (vendor / 'sentinel').write_text('shared dependency')
        source = self.code / 'safety_recovery/train.py'
        scene = self.code.parent / 'completed_scene'
        scene.mkdir()
        (scene / 'scene_manifest.json').write_text('{"test": true}')
        source.chmod(0o444)
        before = source.read_bytes()
        with patch('sys.argv', ['new_experiment.py', 'unit_family']), contextlib.redirect_stdout(io.StringIO()):
            module.main()
        destination = self.archive / 'training/releases/dev_unit_family/saferobot/training'
        self.assertTrue((destination / 'vendor').is_symlink())
        self.assertEqual((destination / 'vendor').resolve(), vendor.resolve())
        self.assertTrue((destination / 'vendor/sentinel').is_file())
        self.assertEqual((destination.parent / 'completed_scene/scene_manifest.json').read_text(), '{"test": true}')
        self.assertEqual(source.read_bytes(), before)
        self.assertFalse(source.stat().st_mode & 0o200)
        copied = destination / 'safety_recovery/train.py'
        self.assertTrue(copied.stat().st_mode & 0o200)
        origin = json.loads((destination.parent.parent / 'DEVELOPMENT_ORIGIN.json').read_text())
        self.assertEqual(origin['family'], 'unit_family')
        self.assertEqual(origin['initial_files']['safety_recovery/train.py'], hashlib.sha256(before).hexdigest())
        command = self.launch.build(self.args(code_root=str(destination), family='unit_family'))
        self.assertEqual(self.command_value(command, '--experiment_family'), 'unit_family')
        with patch('sys.argv', ['new_experiment.py', 'unit_family']), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main()


if __name__ == '__main__':
    unittest.main()
