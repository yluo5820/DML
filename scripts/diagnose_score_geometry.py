"""Describe existing pilot geometry; never construct an environment or rerun a policy."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import os

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/score-selection-pilot-2026-10-29'
OUT = ROOT / 'reports/score-diagnosis-2026-10-29'
SEEDS = list(range(27110, 27118))
STREAMS = list(range(100, 108))
HASHES = {}


def digest(path):
    path = Path(path)
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    HASHES[str(path.relative_to(ROOT))] = value
    return value


def read(path):
    digest(path)
    return json.loads(Path(path).read_text())


def arrays(path):
    digest(path)
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key].copy() for key in data.files}
    assert all(np.isfinite(value).all() for value in result.values())
    return result


def fields(observations):
    """Mapping checked against installed Robosuite1.4.1 and frozen adapter."""
    obs = np.asarray(observations)
    assert obs.shape[-1] == 23
    return {'can_xyz': obs[..., :3], 'eef_xyz': obs[..., 14:17],
            'can_z': obs[..., 2], 'eef_z': obs[..., 16],
            'eef_minus_can': obs[..., 14:17] - obs[..., :3],
            'distance': np.linalg.norm(obs[..., 14:17] - obs[..., :3], axis=-1),
            'finger_joint_difference': obs[..., 21] - obs[..., 22]}


def mapping_error(obs):
    expected = Rotation.from_quat(obs[:, 17:21]).inv().apply(obs[:, :3] - obs[:, 14:17])
    return float(np.max(np.abs(expected - obs[:, 7:10])))


def one_state(obs):
    result = fields(obs)
    return {key: value.tolist() for key, value in result.items()}


def first_difference(left, right):
    length = min(len(left), len(right))
    indices = np.flatnonzero(np.max(np.abs(left[:length] - right[:length]), axis=1) > 1e-9)
    return int(indices[0] + 1) if len(indices) else None


def trajectory(folder, stem):
    metadata = read(folder / (stem + '.json'))
    data = arrays(folder / (stem + '.npz'))
    assert digest(folder / (stem + '.npz')) == metadata['trace_sha256']
    assert metadata['elapsed_steps'] == len(data['observations']) == len(data['actions'])
    assert np.array_equal(data['trace'][:, -23:], data['observations'])
    error = mapping_error(data['observations'])
    # Sensors compute the relative pose with float32 quaternion helpers.
    assert error < 1e-5, error
    geom = fields(data['observations'])
    metrics = {'success': metadata['success'], 'executed_steps': metadata['elapsed_steps'],
               'max_can_z': float(geom['can_z'].max()),
               'final': one_state(data['observations'][-1]),
               'at_steps_after_source': {str(n): one_state(data['observations'][n - 1])
                                         for n in [8, 12, 16, 24, 40] if len(data['observations']) >= n},
               'relative_frame_reconstruction_max_abs_m': error}
    return data, metrics


def summary_range(values):
    x = np.asarray(values)
    return {'min': float(x.min()), 'mean': float(x.mean()), 'max': float(x.max())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, plot_data = [], {}
    for seed in SEEDS:
        folder = RUN / 'pilot' / f'episode-{seed}'
        source = read(folder / 'source.json')
        assert source['eligible'] and source['source_step'] == 40
        assert source['controller']['use_delta'] is False
        for name, wanted in source['files'].items():
            assert digest(folder / name) == wanted
        saved = arrays(folder / 'source_inputs.npz')
        assert np.array_equal(saved['query_history'][-1].astype(np.float32), saved['x'][-1, 23:46])
        source_obs = saved['query_history'][-1]
        choice = read(folder / 'choice.json')
        assert choice['selected_id'] == 'minus_full'
        bank = arrays(folder / 'candidate_inputs.npz')
        assert np.array_equal(bank['full'][0], saved['full'])
        assert np.array_equal(bank['full'][1, :, 3:], saved['full'][:, 3:])
        expected_dx = -.01 * np.sin(np.pi * np.arange(1, 9) / 9) ** 2
        measured_dx = bank['full'][1, 1:9, 0] - bank['full'][0, 1:9, 0]
        assert np.max(np.abs(expected_dx - measured_dx)) < 3e-8
        source_geom = one_state(source_obs)
        record = {'seed': seed, 'source_geometry': source_geom,
                  'source_relative_frame_error_m': mapping_error(source_obs[None]),
                  'nominal_goals_minus_source_can_xyz': (saved['nominal'][:, :3] - source_obs[:3]).tolist(),
                  'minus_full_goals_minus_source_can_xyz': (bank['full'][1, 1:9, :3] - source_obs[:3]).tolist(),
                  'pairs': []}
        first_eight = {'nominal': [], 'minus_full': []}
        for stream in STREAMS:
            traces, metrics = {}, {}
            for arm in ['nominal', 'minus_full']:
                traces[arm], metrics[arm] = trajectory(folder, f'evaluation-{stream}-{arm}')
                first_eight[arm].append(traces[arm]['observations'][:8])
                expected_xyz = bank['full'][0 if arm == 'nominal' else 1, 1:9, :3]
                assert np.array_equal(traces[arm]['actions'][:8, :3], expected_xyz)
            n, c = traces['nominal'], traces['minus_full']
            assert np.array_equal(n['actions'][:8, 3:], c['actions'][:8, 3:])
            record['pairs'].append({'stream': stream, 'nominal': metrics['nominal'], 'minus_full': metrics['minus_full'],
                                   'first_observation_difference_after_source': first_difference(n['observations'], c['observations']),
                                   'first_integration_trace_difference_after_source': first_difference(n['trace'], c['trace']),
                                   'end_intervention_can_displacement_difference_m': (c['observations'][7, :3] - n['observations'][7, :3]).tolist(),
                                   'end_intervention_eef_displacement_difference_m': (c['observations'][7, 14:17] - n['observations'][7, 14:17]).tolist()})
            if stream == 100:
                plot_data[seed] = {'source': source_obs, **traces}
        record['first_eight_observations_identical_across_future_streams'] = {
            arm: all(np.array_equal(items[0], x) for x in items[1:]) for arm, items in first_eight.items()}
        record['outcomes'] = {arm: sum(pair[arm]['success'] for pair in record['pairs']) for arm in ['nominal', 'minus_full']}
        record['arm_summaries'] = {}
        for arm in ['nominal', 'minus_full']:
            record['arm_summaries'][arm] = {
                'max_can_z': summary_range([pair[arm]['max_can_z'] for pair in record['pairs']]),
                'executed_steps': summary_range([pair[arm]['executed_steps'] for pair in record['pairs']]),
                'step16_can_z': summary_range([pair[arm]['at_steps_after_source']['16']['can_z'] for pair in record['pairs']]),
                'step16_eef_z': summary_range([pair[arm]['at_steps_after_source']['16']['eef_z'] for pair in record['pairs']]),
                'step16_eef_can_distance': summary_range([pair[arm]['at_steps_after_source']['16']['distance'] for pair in record['pairs']]),
                'step16_finger_joint_difference': summary_range([pair[arm]['at_steps_after_source']['16']['finger_joint_difference'] for pair in record['pairs']])}
        rows.append(record)
    harm = next(row for row in rows if row['seed'] == 27116)
    assert all(harm['first_eight_observations_identical_across_future_streams'].values())
    assert all(pair['first_observation_difference_after_source'] == 1
               and pair['first_integration_trace_difference_after_source'] == 1
               for pair in harm['pairs'])
    assert harm['source_geometry']['eef_minus_can'][2] == min(row['source_geometry']['eef_minus_can'][2] for row in rows)
    assert harm['source_geometry']['finger_joint_difference'] == min(row['source_geometry']['finger_joint_difference'] for row in rows)
    mapping_files = [RUN / 'collector-source/src/dml_pilot/robomimic_backend.py',
                     RUN / 'collector-source/src/dml_pilot/diffusion_backend.py',
                     ROOT / '.venv/lib/python3.10/site-packages/robosuite/environments/manipulation/pick_place.py',
                     ROOT / '.venv/lib/python3.10/site-packages/robosuite/robots/single_arm.py']
    for path in mapping_files:
        digest(path)
    limits = ['All analysis uses saved arrays only: no environment creation, replay, simulation, policy query or fitting.',
              'Source27116 was chosen for illustration after seeing its harm; all eight sources and all eight nominal/score streams are analyzed.',
              'Plot stream 100 is the first predeclared evaluation stream, not a selected best/worst rollout.',
              'Finger joint difference is qpos_left minus qpos_right, not an independently calibrated fingertip gap.',
              'The object-relative observation vector is in the gripper frame; world metrics use separate world object and eef positions.',
              'Contact forces/contact identity are unavailable. Separation and height traces can suggest loss of object transport but cannot establish a precise contact, slip or collision cause.',
              'The eight initial intervention actions are fixed. Subsequent policy actions respond to the changed history, so later trajectory differences include policy feedback.']
    result = {'kind': 'post-run-existing-data-geometry-diagnostic', 'observation_mapping': {
        '0:3': 'Can world position', '3:7': 'Can world quaternion xyzw',
        '7:10': 'Can position in gripper frame', '10:14': 'Can quaternion in gripper frame',
        '14:17': 'end-effector world position', '17:21': 'end-effector world quaternion xyzw',
        '21:23': 'two gripper joint positions'}, 'rows': rows, 'limitations': limits,
        'input_sha256': HASHES, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / 'geometry.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    report(result)
    plot(plot_data)
    print(json.dumps({'sources': len(rows), 'trajectories': len(rows) * len(STREAMS) * 2,
                      'geometry_json': str(OUT / 'geometry.json')}))


def report(result):
    lines = ['# Saved-trajectory geometry diagnostic', '', 'No new simulation or model fitting was performed.', '',
             '| Source | Eef minus can x/y/z at source (mm) | Finger-joint difference (mm) | Nominal successes | Negative-x successes |',
             '|---:|---|---:|---:|---:|']
    for row in result['rows']:
        g = row['source_geometry']; offset = '/'.join(f'{1000*x:+.1f}' for x in g['eef_minus_can'])
        lines.append(f"| {row['seed']} | {offset} | {1000*g['finger_joint_difference']:.1f} | {row['outcomes']['nominal']}/8 | {row['outcomes']['minus_full']}/8 |")
    harm = next(row for row in result['rows'] if row['seed'] == 27116)
    n, c = harm['arm_summaries']['nominal'], harm['arm_summaries']['minus_full']
    lines += ['', '## Concentrated harm at source 27116', '',
              'This is an outcome-selected diagnostic example. It has the lowest end-effector height relative to the can and the smallest finger-joint difference at the intervention among these eight sources. That is consistent with intervening further into the approach/closing process, but phase was not independently varied or labeled.', '',
              'The physical observations and integration traces diverge after the first corrected command, within the eight-step intervention. The first eight observations are identical across all eight future streams within each action, so the initial physical change does not depend on which future policy stream was selected.', '',
              f"At 16 steps after the source (absolute step 56), the nominal can height ranges {n['step16_can_z']['min']:.4f}–{n['step16_can_z']['max']:.4f}m and its distance from the end effector ranges {1000*n['step16_eef_can_distance']['min']:.1f}–{1000*n['step16_eef_can_distance']['max']:.1f}mm. Under the negative-x correction, can height is {c['step16_can_z']['min']:.4f}–{c['step16_can_z']['max']:.4f}m, while end-effector height is {c['step16_eef_z']['min']:.4f}–{c['step16_eef_z']['max']:.4f}m and separation is {1000*c['step16_eef_can_distance']['min']:.1f}–{1000*c['step16_eef_can_distance']['max']:.1f}mm.", '',
              f"The corrected can reaches at most {c['max_can_z']['min']:.4f}–{c['max_can_z']['max']:.4f}m over its continuations, compared with nominal maxima of {n['max_can_z']['min']:.4f}–{n['max_can_z']['max']:.4f}m. Its finger-joint difference at step 56 shrinks to {1000*c['step16_finger_joint_difference']['min']:.1f}–{1000*c['step16_finger_joint_difference']['max']:.1f}mm while nominal remains {1000*n['step16_finger_joint_difference']['min']:.1f}–{1000*n['step16_finger_joint_difference']['max']:.1f}mm.", '',
              'These traces are consistent with losing sustained object transport after a small initial lift. They do not identify the precise contact/slip/collision mechanism. The intervention leaves the first eight orientation and gripper commands unchanged; later motion includes the base policy reacting to its changed history.', '',
              '## Interpretation across the cohort', '',
              'The same world-x residual has heterogeneous effects at states with different geometry. Source-level success totals were unchanged or higher at seven sources and lower at one; individual lost successes also occurred in two of the sources with net improvement. The all-source table and raw paired metrics retain that heterogeneity. The causal reason for the between-state differences is not isolated here. A phase or geometry gate would be a new hypothesis; no threshold is selected from this cohort.', '',
              '[Existing-trajectory figure](geometry.png) · [Numerical metrics and hashes](geometry.json)', '', '## Limits', '']
    lines.extend('- ' + value for value in result['limitations'])
    (OUT / 'GEOMETRY.md').write_text('\n'.join(lines) + '\n')


def plot(data):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'dml-geometry-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.3), sharex=True, sharey=True, constrained_layout=True)
    for ax, seed in zip(axes.flat, SEEDS):
        row = data[seed]
        for arm, color in [('nominal', '#536c89'), ('minus_full', '#b84749')]:
            obs = row[arm]['observations']; steps = np.arange(1, len(obs)+1)
            chosen = steps <= 64
            ax.plot(steps[chosen], obs[chosen, 2], color=color, label=arm + ' can')
            ax.plot(steps[chosen], obs[chosen, 16], color=color, linestyle=':', alpha=.75, label=arm + ' eef')
        ax.axvspan(0, 8, color='#dbdcdf', alpha=.5)
        ax.set_title(str(seed) + (' — selected harm example' if seed == 27116 else ''), fontsize=9)
        ax.set_xlim(0, 64);ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8, frameon=False)
    for ax in axes[1]: ax.set_xlabel('Control steps after intervention source')
    for ax in axes[:, 0]: ax.set_ylabel('World height (m)')
    fig.suptitle('Existing trajectories: stream 100 for every source; shaded region = changed chunk\nFirst 64 control steps or earlier recorded termination; no new rollouts', fontsize=11)
    fig.savefig(OUT / 'geometry.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
