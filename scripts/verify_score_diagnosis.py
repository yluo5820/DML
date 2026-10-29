"""Cross-check the existing-data diagnosis and preserve its provenance."""
from pathlib import Path
import datetime
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/score-diagnosis-2026-10-29'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    names = ['normalization', 'training', 'response', 'geometry']
    reports = {n: json.loads((OUT / f'{n}.json').read_text()) for n in names}
    inputs = {}

    def merge(mapping, base=ROOT):
        for key, digest in mapping.items():
            path = (base / key).resolve()
            relative = str(path.relative_to(ROOT))
            assert relative not in inputs or inputs[relative] == digest, (relative, 'conflicting input hash')
            inputs[relative] = digest

    for report in reports.values():
        merge(report['input_sha256'])
    prior = {}
    for name in ['mechanism-pilot-2026-10-29', 'score-selection-pilot-2026-10-29']:
        path = ROOT / 'reports' / name / 'verification.json'
        receipt = json.loads(path.read_text())
        assert receipt['passed'], name
        count = 0
        for group in ['raw_artifact_sha256', 'report_artifact_sha256']:
            mapping = receipt.get(group, {})
            merge(mapping, path.parent if group == 'report_artifact_sha256' else ROOT)
            count += len(mapping)
        prior[name] = {'receipt_sha256': sha(path), 'receipt_passed': True,
                       'artifacts_rechecked': count}
    for key, digest in inputs.items():
        assert sha(ROOT / key) == digest, ('changed input', key)

    n, t, r, g = [reports[name] for name in names]
    scripts = {name: ROOT / f'scripts/diagnose_score_{name}.py' for name in names}
    assert sha(scripts['normalization']) == n['code_sha256']['audit_script']
    assert sha(scripts['training']) == t['analysis_script_sha256']
    for name in ['response', 'geometry']:
        assert sha(scripts[name]) == reports[name]['script_sha256']
    assert n['status'] == 'passed' and n['normalizers']['all_127_means_and_scales_recomputed_exact']
    assert sum(c['episodes'] for c in n['raw_cohorts'].values()) == 1536
    assert n['training_rows_for_normalization'] == 15096
    assert all(c['raw_and_production_features_exact'] and c['history_max_absolute_error'] == 0
               for c in n['raw_cohorts'].values())
    assert t['existing_data_only'] and not t['models_retrained'] and not t['new_model_selection']
    assert t['new_rollouts'] == 0
    assert r['natural_test']['eligible_at_40'] == 256
    assert r['natural_test']['member_disagreement_sources'] == 135
    assert r['natural_test']['ensemble_best_correction_counts']['minus_full'] == 218
    assert r['pilot_cohorts']['prospective']['seeds'] == list(range(27110, 27118))
    assert [row['seed'] for row in g['rows']] == list(range(27110, 27118))
    assert sum(row['outcomes']['nominal'] for row in g['rows']) == 52
    assert sum(row['outcomes']['minus_full'] for row in g['rows']) == 52
    for path, digest in r['model_sha256'].items():
        assert sha(ROOT / path) == digest
    derivative_error = max(member['max_absolute_derivative_difference']
                           for cohort in r['pilot_cohorts'].values() for member in cohort['gradients'].values())
    precision_error = max(member['max_float32_float64_forward_difference']
                          for cohort in r['pilot_cohorts'].values() for member in cohort['gradients'].values())
    assert derivative_error < 3e-12 and precision_error < 5e-7
    artifacts = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != 'verification.json')
    artifacts.append(ROOT / 'RESEARCH_PROGRESS.md')
    scripts['verification'] = Path(__file__).resolve()
    result = {
        'schema': 'existing-data-score-diagnosis-verification-v1',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'passed': True,
        'status': 'Complete existing-data diagnosis; no validated intervention remedy',
        'scope': {'new_rollouts': 0, 'models_fitted': 0, 'models_reselected': 0, 'new_gates': 0,
                  'original_primary_result_unchanged': True},
        'checks': {'cross_report_input_hashes_consistent': True, 'all_recorded_inputs_rehashed': True,
                   'recorded_input_count': len(inputs), 'all_diagnostic_script_hashes_match': True,
                   'raw_feature_episode_count': 1536, 'training_normalization_rows': 15096,
                   'pilot_input_count': 12, 'prospective_sources': 8, 'existing_score_probe_sources': 256,
                   'negative_full_choices': 218, 'member_disagreement_sources': 135,
                   'max_derivative_finite_difference_error': derivative_error,
                   'max_float32_float64_forward_difference': precision_error,
                   'nominal_successes_preserved': 52, 'selected_successes_preserved': 52},
        'prior_audits': prior,
        'review': {'independent_read_only_review_completed': True,
                   'scope_corrections_applied': ['Geometric score argmax was diagnostic; executed constant-residual equivalence concerns eight prospective states.',
                                                 'The same fixed negative residual is distinct from the uniform randomized control.'],
                   'limitations': ['Score derivatives are not outcome derivatives.',
                                   'Disagreement is not calibrated uncertainty.',
                                   'Later milestones use different surviving cohorts.',
                                   'Marginal ranges establish neither conditional support nor OOD.',
                                   'No unique training cause or validated remedy was identified.']},
        'script_sha256': {str(path.relative_to(ROOT)): sha(path) for path in scripts.values()},
        'model_sha256': r['model_sha256'],
        'input_sha256': dict(sorted(inputs.items())),
        'report_artifact_sha256': {str(path.relative_to(ROOT)): sha(path) for path in artifacts},
    }
    (OUT / 'verification.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'passed': True, 'inputs_rehashed': len(inputs), 'prior_audits': prior,
                      'max_derivative_error': derivative_error}))


if __name__ == '__main__':
    main()
