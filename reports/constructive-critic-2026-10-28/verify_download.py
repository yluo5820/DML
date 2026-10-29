"""Verify downloaded frozen outputs and replay their decisions; never fit a model."""
import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'scripts'))
from advantage_critic import choose_actions, predict_ensemble, ungated_actions
from evaluate_constructive_critic import summarize_predictions, verify_models
from prepare_constructive_data import audit_cohort, expand, load_cached
from run_constructive_overnight import freeze_method

RUN = PROJECT / 'runs/ice-constructive-critic-2026-10-28'
REMOTE_RUN = '/home/hice1/yluo432/dml-runs/constructive-critic-2026-10-28'
REMOTE_PROJECT = '/storage/ice1/9/8/yluo432/dml-critic-2026-10-28'
OLD_COMPARISON = '/home/hice1/yluo432/dml-runs/can-training-2026-10-19/comparison'
PROTOCOL = PROJECT / 'configs/constructive_critic_2026-10-28.json'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relocate(path):
    for prefix, target in ((REMOTE_RUN, RUN), (REMOTE_PROJECT, PROJECT),
                           (OLD_COMPARISON, PROJECT / 'runs/ice-cached-scores')):
        if path.startswith(prefix + '/'):
            return target / path[len(prefix) + 1:]
    raise ValueError('Unmapped recorded path: ' + path)


def main():
    torch.set_num_threads(1)
    protocol = read(PROTOCOL)
    assert protocol == read(RUN / 'protocol.json')
    result = read(RUN / 'evaluation/result.json')
    assert result['status'] == 'complete' and result['states'] == 128
    assert result['seeds'] == list(range(9000, 9128))
    assert read(RUN / 'workflow_status.json')['status'] == 'complete'
    supervisor = read(RUN / 'supervisor_status.json')
    assert supervisor['status'] == 'completed' and supervisor['exit_code'] == 0
    assert supervisor['supervisor_exit_code'] == 0
    output = read(RUN / 'evaluation/output_manifest.json')
    assert output['status'] == 'complete'
    for name, expected in output['files'].items():
        assert sha(RUN / 'evaluation' / name) == expected, name
    frozen = freeze_method(RUN / 'models', RUN / 'development.npz', PROTOCOL, protocol)
    assert frozen == read(RUN / 'frozen_method.json')
    assert result['selection_sha256'] == frozen['selection_sha256']
    assert result['protocol_sha256'] == sha(PROTOCOL)
    ensembles, selection, _ = verify_models(PROTOCOL, RUN / 'models')
    preparation = read(RUN / 'development.npz.receipt.json')
    assert preparation['status'] == 'complete'
    assert preparation['data_sha256'] == sha(RUN / 'development.npz')
    assert preparation['protocol_sha256'] == sha(PROTOCOL)
    assert preparation['preparation_script_sha256'] == sha(PROJECT / 'scripts/prepare_constructive_data.py')
    recorded_files = {}
    manifests = read(RUN / 'evaluation/input_manifest.json')
    for audit in [*preparation['audits'].values(), manifests['model_audit'], manifests['cohort_audit']]:
        for path, expected in audit['files'].items():
            assert sha(relocate(path)) == expected, path
            recorded_files[path] = expected
    cached, _ = load_cached(PROJECT / 'runs/ice-cached-scores',
                            PROJECT / 'runs/ice-cached-contexts/source_contexts.json', protocol)
    audits, rows_by_role = {}, {}
    for role, folder, key in [('train', 'train', 'new_train_range'),
                              ('validation', 'validation', 'new_validation_range'),
                              ('test', 'fresh_test', 'test_range')]:
        rows, audit, _ = audit_cohort(RUN / folder, protocol, expand([protocol['data'][key]]), role,
            selection_hash=frozen['selection_sha256'] if role == 'test' else None)
        rows_by_role[role] = rows
        audits[role] = {k: audit[k] for k in ('status', 'episodes', 'branches', 'exact_replays', 'reversed_banks')}
    with np.load(RUN / 'development.npz', allow_pickle=False) as data:
        for role in ('train', 'validation'):
            rows = sorted([cached[s] for s in expand(protocol['data']['cached_' + role + '_ranges'])]
                          + rows_by_role[role], key=lambda row: row['seed'])
            assert np.array_equal(data[role + '_seeds'], [r['seed'] for r in rows])
            assert np.array_equal(data[role + '_x'], np.asarray([r['x'] for r in rows]))
            assert np.array_equal(data[role + '_y'], np.asarray([r['y'] for r in rows]))
    with np.load(RUN / 'evaluation/raw_predictions.npz', allow_pickle=False) as raw:
        x, y = raw['x'], raw['y']
        assert np.array_equal(x, np.asarray([r['x'] for r in rows_by_role['test']]))
        assert np.array_equal(y, np.asarray([r['y'] for r in rows_by_role['test']]))
        assert raw['seeds'].tolist() == result['seeds']
        logits = {name: raw[name + '_logits'] for name in ('bce', 'pairwise')}
        prediction_errors = {}
        for name, ensemble in ensembles.items():
            reproduced = predict_ensemble(ensemble, x)
            # Fixed tolerance for cross-platform float32 inference; not trajectory equality.
            assert np.allclose(reproduced, logits[name], rtol=1e-4, atol=1e-5)
            prediction_errors[name] = float(np.max(np.abs(reproduced - logits[name])))
            assert choose_actions(reproduced, selection[name]['threshold'], selection[name]['penalty']).tolist() == result['methods'][name + '_gated']['choices']
            assert ungated_actions(reproduced).tolist() == result['methods'][name + '_ungated']['choices']
        recomputed = summarize_predictions(y, logits, raw['diffusion_risks'], selection,
            bootstrap_repetitions=protocol['collection']['bootstrap_repetitions'],
            bootstrap_seed=protocol['execution']['bootstrap_seed'])
        for key, value in recomputed.items():
            assert result[key] == value, key
    receipt = {'status': 'passed', 'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'run': str(RUN), 'protocol_sha256': sha(PROTOCOL), 'result_sha256': sha(RUN / 'evaluation/result.json'),
        'output_manifest_sha256': sha(RUN / 'evaluation/output_manifest.json'),
        'frozen_model_and_gate_receipt': frozen, 'recorded_input_files_verified': len(recorded_files),
        'declared_evaluation_files_verified': len(output['files']), 'fresh_cohort_audits': audits,
        'development_features_and_labels_match_audited_sources': True,
        'test_features_and_labels_match_audited_sources': True,
        'all_decisions_metrics_and_bootstrap_intervals_recomputed': True,
        'checkpoint_prediction_max_absolute_errors': prediction_errors,
        'checkpoint_prediction_tolerance': {'rtol': 1e-4, 'atol': 1e-5},
        'checkpoint_decisions_match_exactly': True, 'new_fitting_or_test_tuning': False}
    Path(__file__).with_name('verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
