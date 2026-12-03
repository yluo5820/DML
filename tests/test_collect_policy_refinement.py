"""Boundary/provenance tests use fake environments, never scientific sources."""
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from collect_policy_refinement import collect_prefix
from collect_visual_local import natural_seed
from mulligan_runtime import digest


IDENTITY = 'a' * 64
CONFIG = {'decision_step': 60, 'rgb_first_step': 40, 'rgb_last_step': 60,
          'candidates': 32, 'horizon': 400, 'logical_slots': 18,
          'mulligan_policy_sha256': IDENTITY}


class FakeEnvironment:
    def __init__(self, success_at=None):
        self.success_at = success_at
        self.raw = SimpleNamespace(timestep=0, _check_success=self.success,
                                   staged_rewards=self.forbidden_progress)
        self.model_hash = 'b' * 64
        self.reset_calls, self.executed, self.captured = [], [], []
        self.corrupt_render = False
        self.empty_trace = False

    def success(self):
        return self.success_at is not None and self.raw.timestep >= self.success_at

    def forbidden_progress(self):
        raise AssertionError('Privileged progress labels are not prefix inputs')

    def observation(self):
        x = np.arange(23, dtype=np.float32)
        x[0] = self.raw.timestep
        return x

    def reset(self, source):
        self.reset_calls.append(source)
        self.source = source
        self.raw.timestep = 0
        return self.observation()

    def integration(self):
        return np.array([self.raw.timestep, self.source, 0.125], dtype=np.float64)

    def rgb(self):
        self.captured.append(self.raw.timestep)
        if self.corrupt_render:
            self.raw.timestep += 1
        return np.full((256, 256, 3), self.raw.timestep, dtype=np.uint8)

    def snapshot(self):
        return {'source': self.source, 'integration': self.integration(), 'step': self.raw.timestep}

    def commands(self, actions):
        if self.raw.timestep >= 60:
            raise AssertionError('Attempted post-decision execution')
        if len(actions) != 1:
            raise AssertionError('Expected one command at a time')
        if self.empty_trace:
            return {'trace': [], 'step': self.raw.timestep, 'obs': self.observation(), 'success': False}
        before = self.observation()
        action = actions[0].copy()
        self.executed.append(action)
        self.raw.timestep += 1
        return {'trace': [(before, action)], 'obs': self.observation(),
                'success': self.success(), 'step': self.raw.timestep}


class FakePolicy:
    def __init__(self, corruption=None):
        self.calls = []
        self.corruption = corruption

    def bank(self, observations, seeds, n):
        self.calls.append((int(observations[0, 0]), list(seeds), n))
        commands = np.zeros((1, 32, 6, 7), dtype=np.float32)
        commands[0, :, :, 0] = np.arange(32, dtype=np.float32)[:, None] / 100
        commands[0, :, :, 1] = observations[0, 0] / 100
        scores = np.arange(32, dtype=np.float32)[None]
        bank = {'commands': commands, 'normalized': commands.copy(),
                'scores': scores, 'q_members': np.stack((scores, scores + 1), axis=-1),
                'choices': np.array([31], dtype=np.int64), 'noise_sha256': ['c' * 64]}
        if self.corruption == 'choice':
            bank['choices'][0] = 0
        elif self.corruption == 'aggregate':
            bank['scores'] = bank['scores'] + 1
        elif self.corruption == 'shape':
            bank['commands'] = bank['commands'][:, :, :5]
        elif self.corruption == 'nonfinite':
            bank['commands'][0, 0, 0, 0] = np.nan
        elif self.corruption == 'ties':
            bank['scores'][:] = 1
            bank['q_members'][:] = 1
            bank['choices'][0] = 0
        return bank


class CollectPolicyRefinementTests(unittest.TestCase):
    def call(self, output, role='fresh', env=None, policy=None, config=None):
        return collect_prefix(17, role, output, CONFIG if config is None else config,
                              IDENTITY, env or FakeEnvironment(), policy or FakePolicy())

    def test_both_roles_are_prefix_only_with_full_shared_visual_history(self):
        with tempfile.TemporaryDirectory() as root:
            for role in ('dev', 'fresh'):
                with self.subTest(role=role):
                    env, policy = FakeEnvironment(), FakePolicy()
                    output = Path(root) / role
                    receipt = self.call(output, role, env, policy)
                    self.assertEqual(len(env.executed), 60)
                    self.assertEqual(env.raw.timestep, 60)
                    self.assertEqual(env.captured, list(range(40, 61)))
                    self.assertEqual([x[0] for x in policy.calls], list(range(0, 61, 6)))
                    self.assertTrue(all(seed == [natural_seed(17, step)] and n == 32 for step, seed, n in policy.calls))
                    self.assertFalse(receipt['post_decision_outcomes_collected'])
                    self.assertEqual(receipt['post_decision_commands_executed'], 0)
                    self.assertEqual(receipt['phase'], 'prefix_only')
                    self.assertTrue(receipt['allocated'] and receipt['eligible'])
                    data = np.load(output / 'prefix.npz')
                    self.assertEqual(data['rgb'].shape, (21, 256, 256, 3))
                    self.assertEqual(data['commands'].shape, (60, 7))
                    self.assertEqual(data['policy_inputs'].shape, (61, 23))
                    self.assertEqual(data['integration'].shape, (61, 3))
                    self.assertEqual(data['success'].shape, (61,))
                    self.assertFalse(data['success'].any())
                    self.assertNotIn('progress', data.files)
                    self.assertNotIn('progress_stages', data.files)
                    nominal = np.load(output / 'nominal.npz')['commands']
                    self.assertEqual(nominal.dtype, np.dtype('float32'))
                    self.assertTrue(np.all(nominal[:, 1] == np.float32(0.6)))
                    # The step60 selected chunk is saved but never executed.
                    self.assertEqual(data['commands'][-1, 1], np.float32(0.54))
                    self.assertFalse((output / 'episode.npz').exists())

    def test_early_successes_remain_allocated_without_action_banks(self):
        with tempfile.TemporaryDirectory() as root:
            for step in (0, 37, 60):
                for role in ('dev', 'fresh'):
                    with self.subTest(step=step, role=role):
                        env, policy = FakeEnvironment(success_at=step), FakePolicy()
                        out = Path(root) / f'{role}-{step}'
                        receipt = self.call(out, role, env, policy)
                        self.assertTrue(receipt['allocated'] and receipt['early_success'])
                        self.assertFalse(receipt['eligible'])
                        self.assertEqual(receipt['step'], step)
                        self.assertEqual(len(env.executed), step)
                        self.assertFalse((out / 'bank.npz').exists())
                        self.assertFalse((out / 'nominal.npz').exists())
                        self.assertTrue((out / 'snapshot.pkl').exists())
                        self.assertTrue((out / 'pre_action_lock.json').exists())
                        self.assertNotIn(60, [x[0] for x in policy.calls])
                        self.assertIsNone(json.loads((out / 'pre_action_lock.json').read_text())['bank_sha256'])
                        data = np.load(out / 'prefix.npz')
                        self.assertEqual(data['success'].shape, (step + 1,))
                        self.assertEqual(np.flatnonzero(data['success']).tolist(), [step])

    def test_lock_hashes_bind_prefix_snapshot_selected_nominal_and_effective_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'source'
            receipt = self.call(out)
            lock = json.loads((out / 'pre_action_lock.json').read_text())
            self.assertEqual(lock['native_choice'], 31)
            self.assertFalse(lock['outcomes_started'])
            for name, expected in lock['input_files'].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), expected)
            for name, expected in receipt['files'].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), expected)
            prefix = np.load(out / 'prefix.npz')
            queries = json.loads((out / 'policy_queries.json').read_text())
            for query in queries:
                self.assertEqual(query['policy_input_sha256'], digest(prefix['policy_inputs'][query['step']]))
            snapshot = pickle.loads((out / 'snapshot.pkl').read_bytes())
            np.testing.assert_array_equal(snapshot['integration'], prefix['integration'][-1])
            bank, nominal = np.load(out / 'bank.npz'), np.load(out / 'nominal.npz')
            self.assertEqual(bank['commands'][0, 31].tobytes(), nominal['commands'].tobytes())

    def test_existing_output_is_never_overwritten_or_reexecuted(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'source'; out.mkdir()
            sentinel = out / 'keep'; sentinel.write_text('prior attempt')
            env = FakeEnvironment()
            with self.assertRaises(FileExistsError):
                self.call(out, env=env)
            self.assertEqual(sentinel.read_text(), 'prior attempt')
            self.assertEqual(env.reset_calls, [])

    def test_frozen_contract_is_validated_before_environment_execution(self):
        with tempfile.TemporaryDirectory() as root:
            for key, value in [('decision_step', 61), ('rgb_first_step', 39), ('rgb_last_step', 59),
                               ('candidates', 16), ('horizon', 401), ('logical_slots', 17),
                               ('mulligan_policy_sha256', 'd' * 64)]:
                with self.subTest(key=key):
                    config = dict(CONFIG); config[key] = value
                    env = FakeEnvironment()
                    with self.assertRaises(ValueError):
                        self.call(Path(root) / key, env=env, config=config)
                    self.assertEqual(env.reset_calls, [])
            for role in ('train', 'test', 'validation'):
                with self.assertRaises(ValueError): self.call(Path(root) / role, role=role)

    def test_invalid_native_bank_fails_without_executing_any_candidate(self):
        with tempfile.TemporaryDirectory() as root:
            for corruption in ('choice', 'aggregate', 'shape', 'nonfinite'):
                out = Path(root) / corruption
                env = FakeEnvironment()
                with self.assertRaises(ValueError):
                    self.call(out, env=env, policy=FakePolicy(corruption))
                self.assertEqual(env.executed, [])
                self.assertTrue((out / 'failure.json').exists())
                self.assertFalse((out / 'complete.json').exists())

    def test_ties_preserve_native_earliest_slot_rule(self):
        with tempfile.TemporaryDirectory() as root:
            receipt = self.call(Path(root) / 'source', policy=FakePolicy('ties'))
            self.assertEqual(receipt['native_choice'], 0)

    def test_inert_visual_capture_and_exact_one_step_execution_are_required(self):
        with tempfile.TemporaryDirectory() as root:
            for mode in ('corrupt_render', 'empty_trace'):
                env = FakeEnvironment(); setattr(env, mode, True)
                out = Path(root) / mode
                with self.assertRaises(ValueError): self.call(out, env=env)
                self.assertTrue((out / 'failure.json').exists())
                self.assertFalse((out / 'pre_action_lock.json').exists())
                self.assertFalse((out / 'complete.json').exists())
                self.assertLessEqual(len(env.executed), 40)


if __name__ == '__main__':
    unittest.main()
