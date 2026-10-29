#!/usr/bin/env python3
"""Read-only feature/normalization audit of existing detector and pilot artifacts.

No simulator, optimization, fitting, checkpoint modification or model selection.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from presentation_detector import load_model, load_split


ROOT = Path(__file__).resolve().parents[1]
NATURAL = ROOT / 'runs/presentation-detector-2026-10-29'
OUT = ROOT / 'reports/score-diagnosis-2026-10-29'
X_COLUMNS = np.arange(46, 126, 10)
IDS = ['nominal', 'minus_full', 'minus_half', 'plus_half', 'plus_full']
AMPLITUDES = [0., -1., -.5, .5, 1.]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def equal(a, b, message):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and np.array_equal(a, b), message


def source_nodes(path):
    return {n.name: ast.dump(n, include_attributes=False)
            for n in ast.parse(Path(path).read_text()).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def audit_natural(config, frozen, hashes):
    """Reconstruct raw inputs without using the production feature builder."""
    roles, training, future_deltas, step40 = {}, [], [], []
    frozen_data = {str(Path(p).resolve()): h for p, h in frozen['development_inputs_sha256'].items()}
    for role in ['train', 'selection', 'calibration', 'test']:
        allocation = config['splits'][role]
        files = sorted((NATURAL / 'data' / role).glob('shard-*/episode-*/episode.json'),
                       key=lambda p: read(p)['seed'])
        assert [read(p)['seed'] for p in files] == list(range(allocation['seed'], allocation['seed'] + allocation['episodes']))
        independent = np.zeros((len(files), 16, 127), dtype=np.float32)
        valid = np.zeros((len(files), 16), dtype=bool)
        labels, queries, executed_commands, maximum_history_error = [], 0, 0, 0.
        for i, path in enumerate(files):
            metadata = read(path)
            data_path = path.with_name('natural.npz')
            for p in [path, data_path]:
                digest = sha(p); hashes[str(p)] = digest
                if role != 'test':
                    assert frozen_data[str(p.resolve())] == digest, 'Original development data hash differs'
            with np.load(data_path, allow_pickle=False) as data:
                obs, actions = data['observations'], data['actions']
                query_steps, histories, predictions = data['query_steps'], data['observation_history'], data['full_prediction']
                assert len(obs) == len(actions) == metadata['steps']
                assert bool(data['success']) == metadata['success']
                labels.append(float(not metadata['success']))
                for q, step in enumerate(query_steps):
                    step = int(step)
                    assert step == q * 8
                    history, full = histories[q], predictions[q]
                    assert history.shape == (2, 23) and full.shape == (10, 10)
                    equal(history[0], obs[max(0, step-1)], 'Older observation is misaligned')
                    equal(history[1], obs[step], 'Current observation is misaligned')
                    maximum_history_error = max(maximum_history_error, float(np.max(np.abs(history[1] - obs[step]))))
                    take = min(8, len(actions)-step)
                    equal(actions[step:step+take, :3], full[1:1+take, :3], 'Absolute xyz execution differs from scored slots')
                    equal(actions[step:step+take, -1], full[1:1+take, -1], 'Gripper execution differs')
                    executed_commands += take; queries += 1
                    if step > 120:
                        continue
                    independent[i, q, :46] = history.astype(np.float32).reshape(46)
                    independent[i, q, 46:126] = full.astype(np.float32)[1:9].reshape(80)
                    independent[i, q, 126] = step / 400.
                    valid[i, q] = True
                    if role == 'train':
                        training.append(independent[i, q].copy())
                        if step == 40:
                            step40.append({'seed': metadata['seed'], 'x': independent[i, q].copy()})
                        if step+8 < len(obs):
                            future_deltas.append((obs[step+8] - history[-1].astype(np.float32)).astype(np.float32))
        # Production loader is the object under test, not the independent constructor.
        actual = load_split(NATURAL, role, config)
        equal(actual['x'], independent, 'Production feature builder differs from independent reconstruction')
        equal(actual['valid'], valid, 'Production valid mask differs')
        equal(actual['y'], labels, 'Failure-label direction differs')
        roles[role] = {'episodes': len(files), 'queries_audited_all_timesteps': queries,
                       'executed_commands_audited': executed_commands,
                       'valid_prefix_rows_through_step120': int(valid.sum()),
                       'history_max_absolute_error': maximum_history_error,
                       'raw_and_production_features_exact': True,
                       'absolute_xyz_and_gripper_execution_exact': True,
                       'original_development_hash_anchor': role != 'test'}
    return roles, np.asarray(training), np.asarray(future_deltas), step40


def recompute_normalization(raw, delta, floor):
    wide = raw.astype(np.float64)
    mean64 = wide.mean(axis=0)
    std64 = np.sqrt(((wide-mean64)**2).mean(axis=0))
    mean = mean64.astype(np.float32)
    scale = np.maximum(std64, floor).astype(np.float32)
    mean[-1] = 0.; scale[-1] = 1.
    dw = delta.astype(np.float64)
    ds = np.maximum(np.sqrt(((dw-dw.mean(axis=0))**2).mean(axis=0)), floor).astype(np.float32)
    return (mean, scale, ds), std64


def pilot_checks(name, norm, models, train_raw, nearest_rows, hashes):
    run = ROOT / 'runs' / name
    prior_audit = read(ROOT/'reports'/name/'verification.json')
    assert prior_audit['passed'] and prior_audit['status'] == 'complete'
    mean, scale, _ = norm
    rows = []
    train_min, train_max = train_raw[:, 46:126].min(0), train_raw[:, 46:126].max(0)
    context = np.asarray([r['x'][:46] for r in nearest_rows])
    envelope = np.sin(np.pi * np.arange(1, 9) / 9.)**2
    for folder in sorted((run / 'pilot').glob('episode-*')):
        seed = int(folder.name.split('-')[-1])
        assert read(folder / 'complete.json')['eligible']
        source = read(folder/'source.json')
        assert source['controller']['use_delta'] is False and source['controller']['position_limits'] is None
        for filename, digest in source['files'].items():
            assert sha(folder/filename) == digest, 'Source artifact differs from collection receipt'
        for p in [folder/'source_inputs.npz', folder/'candidate_inputs.npz', folder/'source.json', folder/'candidate_manifest.json']:
            hashes[str(p)] = sha(p)
            assert prior_audit['raw_artifact_sha256'][str(p)] == hashes[str(p)], 'Artifact differs from completed independent pilot audit'
        with np.load(folder/'source_inputs.npz', allow_pickle=False) as data:
            features, full, nominal, history = (data[k].copy() for k in ['x', 'full', 'nominal', 'query_history'])
        with np.load(folder/'candidate_inputs.npz', allow_pickle=False) as data:
            bank, zs = data['full'].copy(), data['z'].copy()
        equal(features[-1, :46], history.astype(np.float32).ravel(), 'Source observation encoding differs')
        equal(features[-1, 46:126], full[1:9].ravel(), 'Source current action encoding differs')
        equal(features[:, -1], (np.arange(6)*8/400.).astype(np.float32), 'Source query times differ')
        equal(nominal[:, :3], full[1:9, :3], 'Nominal xyz is not raw policy absolute xyz')
        equal(bank[0], full, 'Zero correction is not exact')
        packed = np.repeat(features[None], 5, axis=0)
        actual_peak = 0.
        for index, amplitude in enumerate(AMPLITUDES):
            expected = full.copy()
            if amplitude:
                expected[1:9, 0] = (full[1:9, 0].astype(np.float64) + .01 * amplitude * envelope).astype(np.float32)
            equal(bank[index], expected, 'Candidate map/sign/axis differs')
            equal(zs[index], [amplitude, 0., 0.], 'Candidate parameter differs')
            packed[index, -1, 46:126] = bank[index, 1:9].ravel()
            changed = np.argwhere(packed[index] != features)
            expected_positions = set() if index == 0 else {(5, int(c)) for c in X_COLUMNS}
            assert {tuple(p) for p in changed} == expected_positions, 'Unexpected score features changed'
            actual_peak = max(actual_peak, float(np.max(np.abs(bank[index, 1:9, 0]-full[1:9, 0]))))
        manifest = read(folder/'candidate_manifest.json')
        logits, encoder_errors = [], []
        for model in models:
            captured = []
            hook = model.encoder[0].register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach().clone()))
            with torch.inference_mode():
                output = model(torch.from_numpy(packed))[0][:, -1].numpy()
            hook.remove()
            expected_z = (packed - mean) / scale
            equal(captured[0].numpy(), expected_z, 'Encoder did not receive exactly one normalization')
            encoder_errors.append(float(np.max(np.abs(captured[0].numpy()-expected_z))))
            logits.append(output)
        equal(np.asarray(logits), manifest['scores']['member_failure_logits'], 'Saved score differs from reinference')
        equal(-np.mean(logits, axis=0), manifest['scores']['negative_mean_failure_logit'], 'Score direction/ensemble reduction differs')
        for metadata in folder.glob('*.json'):
            if not metadata.name.startswith(('evaluation-', 'discovery-')):
                continue
            receipt = read(metadata)
            assert sha(folder/receipt['trace_file']) == receipt['trace_sha256']
            hashes[str(metadata)] = sha(metadata)
            hashes[str(folder/receipt['trace_file'])] = receipt['trace_sha256']
            cid = metadata.stem.split('-', 2)[2]
            with np.load(folder/receipt['trace_file'], allow_pickle=False) as data:
                actions = data['actions'];take=min(8, len(actions))
                equal(actions[:take, :3], bank[IDS.index(cid), 1:1+take, :3], 'Correction scored/executed xyz differs')
                equal(actions[:take, 3:], nominal[:take, 3:], 'Correction altered executed rotation/gripper')
        q = packed[:, -1, 46:126]
        standardized_changes = ((packed[:, -1] - features[-1]) / scale)[:, X_COLUMNS]
        distances = np.sqrt(np.sum(((context-features[-1, :46])/scale[:46])**2, axis=1))
        nearest = np.argsort(distances)[:5]
        rows.append({'seed': seed, 'causal_features_and_raw_execution_exact': True,
                     'single_normalization_encoder_max_absolute_error': encoder_errors,
                     'score_reinference_and_direction_exact': True,
                     'peak_absolute_correction_m': actual_peak,
                     'max_normalized_x_correction_per_slot': np.max(np.abs(standardized_changes), axis=0).tolist(),
                     'max_absolute_normalized_x_correction': float(np.max(np.abs(standardized_changes))),
                     'candidate_action_features_outside_global_training_marginal_range': {
                         cid: int(((v < train_min) | (v > train_max)).sum()) for cid, v in zip(IDS, q)},
                     'candidate_x_features_outside_global_training_marginal_range': {
                         cid: int(((v[::10] < train_min[::10]) | (v[::10] > train_max[::10])).sum()) for cid, v in zip(IDS, q)},
                     'candidate_max_abs_action_zscore': {cid: float(np.max(np.abs((v-mean[46:126])/scale[46:126]))) for cid, v in zip(IDS, q)},
                     'nearest_training_step40_observation_contexts': [
                         {'seed': nearest_rows[i]['seed'], 'standardized_observation_l2': float(distances[i])}
                         for i in nearest]})
    return rows


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    config, frozen = read(NATURAL/'protocol.json'), read(NATURAL/'frozen_models.json')
    hashes = {str(NATURAL/'protocol.json'): sha(NATURAL/'protocol.json'),
              str(NATURAL/'frozen_models.json'): sha(NATURAL/'frozen_models.json')}
    frozen_source = NATURAL/'collector-source/scripts/presentation_detector.py'
    assert sha(frozen_source) == frozen['files_sha256'][str(frozen_source)]
    selected_nodes = ['load_split', 'normalizers', 'Detector', 'tensors', 'losses', 'fit', 'load_model']
    old, current = source_nodes(frozen_source), source_nodes(ROOT/'scripts/presentation_detector.py')
    assert all(old[k] == current[k] for k in selected_nodes), 'Training/inference preprocessing code changed'
    roles, raw, delta, nearest_rows = audit_natural(config, frozen, hashes)
    norm, std64 = recompute_normalization(raw, delta, config['models']['feature_std_floor'])
    checkpoints, models = [], []
    for seed in [11, 22, 33]:
        path = NATURAL/'models'/f'action_gru-{seed}.pt'
        digest = sha(path); hashes[str(path)] = digest
        assert digest == frozen['files_sha256'][str(path)]
        saved = torch.load(path, map_location='cpu', weights_only=False)
        model = load_model(path)
        for name, expected, from_tuple in zip(['mean', 'scale', 'delta_scale'], norm, saved['norm']):
            equal(expected, from_tuple, 'Normalizer tuple differs from independent training-only reconstruction')
            equal(expected, saved['state'][name].numpy(), 'Checkpoint state normalizer differs')
            equal(expected, getattr(model, name).numpy(), 'Loaded runtime normalizer differs')
        checkpoints.append({'seed': seed, 'sha256': digest, 'norm_tuple_state_and_runtime_exact': True})
        models.append(model)
    pilots = {name: pilot_checks(name, norm, models, raw, nearest_rows, hashes) for name in
              ['mechanism-pilot-2026-10-29', 'score-selection-pilot-2026-10-29']}
    mean, scale, _ = norm
    result = {'status': 'passed', 'scope': 'Existing artifacts only; no simulation, fitting or selection',
              'raw_feature_convention': '46 observation-history + 8x10 raw absolute policy-action slots + step/400',
              'raw_cohorts': roles, 'code_semantics_equal_between_frozen_training_and_current': selected_nodes,
              'code_sha256': {'frozen_training': sha(frozen_source), 'current': sha(ROOT/'scripts/presentation_detector.py'), 'audit_script': sha(__file__)},
              'training_rows_for_normalization': len(raw), 'future_delta_rows': len(delta),
              'normalizers': {'checkpoints': checkpoints,
                              'all_127_means_and_scales_recomputed_exact': True,
                              'feature_std_floor': config['models']['feature_std_floor'],
                              'features_below_floor': np.flatnonzero(std64 < config['models']['feature_std_floor']).tolist(),
                              'action_x_columns': X_COLUMNS.tolist(),
                              'action_x_mean': mean[X_COLUMNS].tolist(), 'action_x_scale': scale[X_COLUMNS].tolist(),
                              'action_x_raw_std': std64[X_COLUMNS].tolist(),
                              'action_x_floor_hits': int((std64[X_COLUMNS] < config['models']['feature_std_floor']).sum())},
              'pilots': pilots,
              'limitations': ['Passing these checks excludes the tested feature, sign, horizon, hash and normalization mismatches; it does not certify every dependency or model design choice.',
                              'Marginal ranges and distances do not establish joint state/action support or reliable intervention values.',
                              'The normalizer uses all valid natural queries through step120, while failure BCE targets only declared milestones; this is the recorded training design, not a reconstruction discrepancy.',
                              'The output score is a negative average failure logit, not a calibrated improvement probability.',
                              'Test raw files are recorded by current hashes; the original freeze receipt anchors development data only.'],
              'input_sha256': hashes}
    (OUT/'normalization.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    maxima = [r['max_absolute_normalized_x_correction'] for rows in pilots.values() for r in rows]
    outside = {name: sum(any(r['candidate_x_features_outside_global_training_marginal_range'].values()) for r in rows) for name, rows in pilots.items()}
    lines = ['# Implementation and normalization audit', '',
             'Status: **PASSED** for the checks below. Existing artifacts only; no simulation, training or model selection.', '',
             f"Independently checked raw history/action alignment and feature construction for {sum(r['episodes'] for r in roles.values())} original episodes across all four splits. Observation histories match the prior/current saved observations exactly; executable xyz/gripper values match policy slots [1:9]. Failure labels are 1 for failure.", '',
             f"Reconstructed training-only normalization from {len(raw)} valid prefixes through step120 without calling the production normalizer. All 127 means/scales, auxiliary delta scales, checkpoint tuples, actual state buffers and loaded model buffers match exactly for seeds11/22/33. The relevant frozen-training and current code ASTs agree.", '',
             f"The eight action-x standard deviations range from {scale[X_COLUMNS].min():.6f} to {scale[X_COLUMNS].max():.6f} m; none hit the 0.01 floor. The largest tested correction is {max(maxima):.6f} standardized units (maximum over all slots/candidates; differences across source rounding are negligible).", '',
             'For all 12 pilot states, only the current query’s eight x coordinates change. Nominal and unaffected history/orientation/gripper/time are exact. Recorded executed xyz matches the independently reconstructed sine correction. Encoder hooks verify exactly one normalization, and all saved member logits and ensemble reductions reproduce exactly.', '',
             f"Sources with any x candidate coordinate outside the global training marginal range: {outside}. Full action-z summaries and the five nearest training observation contexts at step40 are in normalization.json. These are descriptive support checks, not proof of joint or conditional support.", '',
             'No sign flip, slot-order error, action/history mismatch, wrong normalizer, duplicate normalization, checkpoint mixup or correction-unit discrepancy was found in these tests. This shifts attention toward what the frozen score learned and whether its natural-rollout objective constrains intervention rankings; it does not by itself prove the training explanation.', '',
             'The normalizer summarizes all valid natural queries through step120, while the failure loss is evaluated at steps40/80/120. That is the implemented training design. No alternate normalization is selected or evaluated as a remedy here.', '',
             'Exact checks, cohort counts, per-source measurements and input hashes: [normalization.json](normalization.json).', '']
    (OUT/'NORMALIZATION.md').write_text('\n'.join(lines))
    print(json.dumps({'status': 'passed', 'episodes': sum(r['episodes'] for r in roles.values()), 'training_prefixes': len(raw), 'action_x_scale': scale[X_COLUMNS].tolist(), 'max_normalized_correction': max(maxima), 'outside_marginal_sources': outside}))


if __name__ == '__main__':
    main()
