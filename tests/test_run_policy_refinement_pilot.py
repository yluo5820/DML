"""Orchestration checks use deterministic doubles and no scientific simulator."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from test_collect_policy_refinement import FakeEnvironment, FakePolicy, CONFIG, IDENTITY
import run_policy_refinement_pilot as runner


def test_retry_budget_includes_prior_allocation_and_actual_slurm_end():
    from audit_policy_refinement_pilot import verify_allocation_budget
    cfg = {'runtime_budget_seconds': 28800}
    start = 1796500000.
    lock = runner.allocation_budget(cfg, start, start + 28140 - 120, 617)
    verify_allocation_budget(lock, cfg)
    assert lock['allocation_start_unix'] == start
    assert lock['allocation_deadline_unix'] - start == 28020
    assert lock['prior_allocation_seconds'] == 617
    for duration, prior in [(28800, 617), (28184, 617), (0, 617), (28140, -1), (float('nan'), 617)]:
        with pytest.raises(ValueError):
            runner.allocation_budget(cfg, start, start + duration, prior)
        invalid = dict(allocation_start_unix=start, allocation_deadline_unix=start + duration,
                       prior_allocation_seconds=prior)
        with pytest.raises((AssertionError, ValueError)):
            verify_allocation_budget(invalid, cfg)
    original = dict(allocation_start_unix=start, allocation_deadline_unix=start+28800)
    verify_allocation_budget(original, cfg)


def config():
    return {**CONFIG, 'sources': {'engineering': [900, 901], 'dev': list(range(8)), 'fresh': list(range(8, 40))},
        'futures': {'dev': list(range(100, 104)), 'fresh': list(range(100, 108))},
        'invalid_construction_policy': 'nominal_keep_logical_slot',
        'runtime_budget_seconds': 28800, 'verification_reserve_seconds': 600,
        'construction_workers': 4,
        'conservative_runtime_factor': 1.5, 'storage_budget_bytes': 10**10, 'storage_reserve_bytes': 10**8,
        'storage_budget_inodes': 10000, 'storage_reserve_inodes': 256,
        'quota_user': 'test', 'quota_mount': '/storage/ice1', 'order_check_sources': [0, 8]}


class Policy(FakePolicy):
    def check_native_batch(self, observations, n=32):
        assert n == 32
        return {'commands': 0., 'q_members': 0.}


class Scorer:
    def __init__(self): self.calls = 0

    def score(self, prefix_path, observation, commands):
        self.calls += 1
        assert not list(prefix_path.parent.parent.glob('outcome-*.npz'))
        np.testing.assert_array_equal(np.load(prefix_path)['policy_inputs'][-1], observation)
        return {'scores_native': np.arange(18, dtype=np.float32),
            'scores_foresight': -np.arange(18, dtype=np.float32),
            'scores_fierce': np.zeros(18, dtype=np.float32),
            'encoded_prefix': np.zeros((21, 2, 3), np.float32), 'encoded_steps': np.arange(40, 61),
            'choices': {'nominal': 0, 'neutral_replan': 1, 'native': 17, 'foresight': 17, 'fierce': 0},
            'receipt': {'passed': True}}


class Services:
    def __init__(self, *, failure_slot=None, early=None, bad_replay=False):
        self.env, self.policy, self.scorer = FakeEnvironment(early), Policy(), Scorer()
        self.failure_slot, self.bad_replay = failure_slot, bad_replay
        self.build_calls, self.rollout_calls = 0, 0

    def build(self, snapshot, nominal, output):
        self.build_calls += 1
        output.mkdir(); runner.write_new(output / 'dummy.json', {'source': snapshot['source']})
        self.directory = output.parent
        result = []
        for slot in range(18):
            command = nominal.copy()
            # Neutral is exact nominal; all nonzero proposals are one exact
            # second executable chunk, preserving all eighteen logical slots.
            if slot >= 2: command[:, 0] += np.float32(.01)
            passed = slot != self.failure_slot
            result.append({'commands': command if passed else None, 'accepted': passed,
                'receipt': {'passed': passed}, 'rejection_reason': None if passed else 'fixed_budget_exhausted'})
        return result

    def farm(self, lanes):
        return SimpleNamespace(call=lambda *args: None, lanes=lanes)

    def rollout(self, farm, snapshot, commands, futures):
        self.rollout_calls += 1
        lock = runner.read(self.directory / 'choice-lock.json')
        assert not lock['post_decision_outcomes_started']
        assert lock['choices']['native'] == 17
        for name, digest in lock['pre_execution_hashes'].items():
            assert runner.sha(self.directory / name) == digest
        altered = self.bad_replay and self.rollout_calls > 2
        rows, traces, states = [], [], []
        for future in futures:
            success = bool(commands[0, 0] > .315)
            rows.append({'success': success, 'step': 66, 'final_state_sha256': 'e' * 64})
            traces.append({'inputs': np.zeros((6, 23), np.float32), 'actions': commands.copy(),
                'rewards': np.zeros(6), 'success': np.array([False] * 5 + [success]),
                'steps': np.arange(61, 67), 'integration_hashes': np.zeros((6, 32), np.uint8)})
            states.append(np.full((6, 3), future + int(altered), dtype=float))
        return {'rows': rows, 'traces': traces, 'integration': states, 'elapsed': .2,
            'inference_seconds': .1, 'physics_seconds': .1, 'queries': 0,
            'bank_queries': runner.RecordingPolicy(self.policy).arrays(len(futures))}


class SourceTests(unittest.TestCase):
    def test_locks_before_outcomes_exact_dedup_and_explicit_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'source'; services = Services(failure_slot=3)
            result = runner.run_source(8, 'fresh', directory, config(), IDENTITY, services, check_order=True)
            self.assertEqual(result['logical_slots'], 18)
            self.assertEqual(result['unique_executable_chunks'], 2)
            self.assertEqual(result['construction_failures'], 1)
            self.assertEqual(services.rollout_calls, 5)  # Two forward, two reverse, nominal replay.
            self.assertEqual(services.env.raw.timestep, 60)
            bank = np.load(directory / 'executable-bank.npz')
            self.assertEqual(bank['representatives'].tolist(), [0, 0, 2, 0] + [2] * 14)
            receipt = runner.read(directory / 'construction-receipts.json')[3]
            self.assertTrue(receipt['nominal_fallback'])
            self.assertEqual(receipt['rejection_reason'], 'fixed_budget_exhausted')
            success = np.load(directory / 'outcomes.npz')['success']
            self.assertEqual(success.shape, (18, 8))
            self.assertFalse(success[3].any()); self.assertTrue(success[2].all())
            self.assertIn('prefix/complete.json', result['files'])
            packed = np.load(directory / 'outcome-02.npz')
            self.assertEqual(json.loads(packed['receipt_json'].tobytes())['futures'], list(range(100, 108)))
            self.assertEqual(packed['query_scores'].shape, (0, 8, 32))
            before = services.rollout_calls
            resumed = runner.run_source(8, 'fresh', directory, config(), IDENTITY, services)
            self.assertEqual(resumed, result)
            self.assertEqual(services.rollout_calls, before)
            (directory / 'prefix/complete.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'hashes changed'):
                runner.run_source(8, 'fresh', directory, config(), IDENTITY, services)

    def test_engineering_rejection_is_not_executed_as_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'source'; services = Services(failure_slot=2)
            with self.assertRaisesRegex(RuntimeError, 'no fallback execution'):
                runner.run_source(900, 'engineering_fresh', directory, config(), IDENTITY, services)
            self.assertEqual(services.rollout_calls, 0)
            self.assertTrue((directory / 'choice-lock.json').exists())
            with self.assertRaisesRegex(RuntimeError, 'refusing overwrite'):
                runner.run_source(900, 'engineering_fresh', directory, config(), IDENTITY, services)

    def test_early_success_allocated_without_scoring_or_continuation(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'source'; services = Services(early=37)
            result = runner.run_source(8, 'fresh', directory, config(), IDENTITY, services, check_order=True)
            self.assertTrue(result['early_success'] and result['allocated'])
            self.assertFalse(result['exact_replay_and_order'])
            self.assertEqual(result['replay_status'], 'not_applicable_early_success')
            self.assertEqual(services.build_calls + services.rollout_calls + services.scorer.calls, 0)
            self.assertTrue(np.load(directory / 'outcomes.npz')['success'].all())
            self.assertEqual(np.flatnonzero(np.load(directory / 'prefix/prefix.npz')['success']).tolist(), [37])
            runner.verified_source(directory, config(), 8, 'fresh', list(range(100, 108)))

    def test_replay_failure_preserves_attempt_without_completion(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'source'
            with self.assertRaisesRegex(ValueError, 'replay/order differs'):
                runner.run_source(8, 'fresh', directory, config(), IDENTITY, Services(bad_replay=True), check_order=True)
            self.assertTrue((directory / 'reverse-02.npz').exists())
            self.assertFalse((directory / 'complete.json').exists())

    def test_development_freeze_requires_every_source_and_changes_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root); cfg = config()
            with self.assertRaises(FileNotFoundError): runner.freeze_development(run, cfg)
            for source in cfg['sources']['dev']:
                runner.run_source(source, 'dev', run / 'dev' / str(source), cfg, IDENTITY, Services(early=0))
            lock = runner.freeze_development(run, cfg)
            self.assertEqual(len(lock['completed_source_sha256']), 8)
            self.assertFalse(lock['settings_changed'] or lock['added_methods'] or lock['constant_selector_fitted'])
            self.assertEqual(runner.freeze_development(run, cfg), lock)


class GateTests(unittest.TestCase):
    def measurement(self):
        return {'prefix_seconds': 1., 'construction_scoring_seconds': 2., 'outcome_seconds': 1.,
            'outcome_executed_steps': 8 * 340, 'lanes': 8,
            'prefix_construction_bytes': 1000, 'outcome_bytes': 1000}

    def test_full_cohort_resource_gate_includes_replays_and_full_horizon(self):
        cfg = config(); quota = {'available_bytes': 10**10, 'available_inodes': 10000}
        gate = runner.project_resources(self.measurement(), cfg, 10000, quota)
        self.assertTrue(gate['passed'])
        self.assertEqual(gate['science_sources'], 40)
        self.assertEqual(gate['projected_seconds_including_reserve'], 1.5 * (40 * 21 + 2 * 19 + 4 * 40) + 600)
        self.assertEqual(gate['scientific_order_check_sources'], 2)
        short = self.measurement(); short['outcome_executed_steps'] //= 10
        self.assertEqual(runner.project_resources(short, cfg, 100000, quota)['full_horizon_scaling'], 10)
        for remaining, q in [(100, quota), (10000, {**quota, 'available_bytes': 10}),
                             (10000, {**quota, 'available_inodes': 300})]:
            self.assertFalse(runner.project_resources(self.measurement(), cfg, remaining, q)['passed'])
        only = runner.project_resources(self.measurement(), cfg, 10000, quota, engineering_banks=0, remaining_sources=[39])
        self.assertEqual(only['science_sources'], 1); self.assertEqual(only['scientific_order_check_sources'], 0)

    def test_user_quota_is_parsed_and_unparseable_output_fails_closed(self):
        reply = SimpleNamespace(stdout='Disk quotas for user test\nFilesystem kbytes quota limit grace files quota limit grace\n/storage/ice1 1000 10000 12000 - 30 1000 2000 -\n')
        with patch.object(runner.subprocess, 'run', return_value=reply) as call:
            quota = runner.quota_available(config())
            self.assertEqual(quota['available_bytes'], 9000 * 1024)
            self.assertEqual(quota['available_inodes'], 970)
            self.assertEqual(call.call_args[0][0], ['lfs', 'quota', '-u', 'test', '/storage/ice1'])
        with patch.object(runner.subprocess, 'run', return_value=SimpleNamespace(stdout='not a quota')):
            with self.assertRaises(ValueError): runner.quota_available(config())

    def test_audit_gate_requires_both_independent_fields(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'gate.json'
            for value, good in [({'screen_passed': True, 'nonzero_passed': 32, 'nonzero_required': 32}, True),
                    ({'screen_passed': True}, False), ({'passed': True}, False),
                    ({'frozen_controller_screen_passed': True, 'independent_record_consistency_verified': True}, True),
                    ({'passed': True, 'frozen_controller_screen_passed': True}, False),
                    ({'passed': True, 'independent_record_consistency_verified': False}, False)]:
                path.write_text(json.dumps(value))
                if good: self.assertEqual(runner._passed(path), runner.sha(path))
                else:
                    with self.assertRaises(ValueError): runner._passed(path)

    def test_recording_proxy_captures_existing_query_without_extra_inference(self):
        policy = Policy(); recorder = runner.RecordingPolicy(policy)
        obs = np.zeros((1, 23), np.float32)
        bank = recorder.bank(obs, [123], n=32)
        arrays = recorder.arrays(1)
        self.assertEqual(len(policy.calls), 1)
        np.testing.assert_array_equal(arrays['selected_commands'][0, 0], bank['commands'][0, 31])
        np.testing.assert_array_equal(arrays['q_members'][0], bank['q_members'])
        self.assertEqual(arrays['actor_noise_sha256'][0, 0].tobytes().hex(), 'c' * 64)
        with self.assertRaises(ValueError): recorder.bank(obs, [123], n=16)
        self.assertEqual(len(policy.calls), 1)

    def test_spawned_construction_matches_sequential_inverse_and_keeps_failure_receipts(self):
        tasks = [.25, .5, 1., None]
        sequential = list(runner.ordered_conversions(tasks, 1, worker=synthetic_inverse))
        parallel = list(runner.ordered_conversions(tasks, 4, worker=synthetic_inverse))
        for (a, ra), (b, rb) in zip(sequential, parallel):
            if a is None: self.assertIsNone(b)
            else: self.assertTrue(runner.exact(a, b))
            self.assertEqual({k:v for k,v in ra.items() if k != 'elapsed_seconds'},
                             {k:v for k,v in rb.items() if k != 'elapsed_seconds'})
        self.assertIsNone(parallel[-1][0]); self.assertFalse(parallel[-1][1]['passed'])
        self.assertEqual(parallel[-1][1]['predictor_calls'], 3)

    def test_repository_pilot_config_matches_fixed_runner_contract(self):
        path = Path(__file__).resolve().parents[1] / 'configs/policy_refinement_pilot_2026-12-01.json'
        self.assertEqual(len(runner.validate_protocol(runner.read(path))), 64)

    def test_prepare_binds_staged_inputs_and_refuses_manifest_tampering(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); bundle = root / 'bundle'; bundle.mkdir()
            (bundle / 'reference').mkdir(); (bundle / 'encoder').mkdir()
            (bundle / 'reference/runtime.py').write_text('pass\n')
            (bundle / 'encoder/model.py').write_text('pass\n')
            generated = ['reference/mulligan.egg-info/PKG-INFO', 'reference/build/lib/mulligan.py',
                         'encoder/__pycache__/model.pyc', 'reference/dist/model.whl']
            for name in generated:
                path = bundle / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('generated\n')
            frozen = bundle / 'frozen'; frozen.mkdir()
            (frozen / 'model').write_bytes(b'frozen model')
            runner.write_new(frozen / 'manifest.json', {'files': {'model': runner.sha(frozen / 'model')}})
            inputs = bundle / 'pilot-inputs'; inputs.mkdir()
            runner.write_new(inputs / 'local-gate.json', {'screen_passed': True, 'nonzero_passed': 32, 'nonzero_required': 32})
            runner.write_new(inputs / 'local-audit.json', {'frozen_controller_screen_passed': True, 'independent_record_consistency_verified': True})
            runner.write_new(inputs / 'manifest.json', {'files': {p.name: runner.sha(p) for p in inputs.iterdir()}})
            runner.write_new(inputs / 'platform-static.json', {'test_only': 'bound by prepare; validated by runtime and audit'})
            runner.write_new(bundle / 'submission-manifest.json', {'frozen_model_bundle_manifest_sha256': runner.sha(frozen / 'manifest.json'), 'dml_revision': '1' * 40})
            cfg = config(); cfg['paths'] = {'frozen_bundle': 'frozen', 'encoder_source': 'encoder'}
            for key in ('geometry_receipt', 'workspace_receipt', 'passive_receipt', 'gtdynamics_binary', 'encoder_checkpoint'):
                cfg['paths'][key] = 'frozen/model'
            for key in ('local_gate_receipt', 'node_gate_receipt'): cfg['paths'][key] = 'pilot-inputs/local-gate.json'
            for key in ('local_audit_receipt', 'node_audit_receipt'): cfg['paths'][key] = 'pilot-inputs/local-audit.json'
            run = root / 'run'; (run / 'logs').mkdir(parents=True)
            lock = runner.prepare(run, cfg, bundle, 123.)
            self.assertEqual(lock['allocation_deadline_unix'], 123. + 28800)
            self.assertIn('frozen/model', lock['staging_asset_hashes'])
            self.assertIn('pilot-inputs/platform-static.json', lock['staging_asset_hashes'])
            self.assertIn('scripts/policy_refinement_platform.py', lock['source_hashes'])
            self.assertIn('scripts/policy_refinement_constrained_inverse.py', lock['source_hashes'])
            self.assertIn('reference/runtime.py', lock['staging_asset_hashes'])
            self.assertIn('encoder/model.py', lock['staging_asset_hashes'])
            for name in generated:
                self.assertNotIn(name, lock['staging_asset_hashes'])
                (bundle / name).unlink()
            self.assertEqual(runner.prepare(run, cfg, bundle, 123.), lock)
            (frozen / 'model').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'staging asset changed'):
                runner.prepare(run, cfg, bundle, 123.)


def synthetic_inverse(scale):
    from test_policy_refinement_constrained_inverse import CoupledPredictor, request, convert
    from policy_refinement_controller_model import ControllerInverseFailure
    nominal, offsets = request()
    if scale is not None: offsets *= scale
    try:
        return convert(CoupledPredictor(fail_at=3 if scale is None else None), nominal, offsets)
    except ControllerInverseFailure as error:
        return None, error.receipt


if __name__ == '__main__': unittest.main()
