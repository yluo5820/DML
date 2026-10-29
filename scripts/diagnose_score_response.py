"""Offline response diagnostics for frozen detectors; no fitting or simulation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from presentation_detector import load_model, load_split


ORDER = ['nominal', 'minus_full', 'minus_half', 'plus_half', 'plus_full']
AMPLITUDES = np.array([0., -1., -.5, .5, 1.])
MEMBERS = [11, 22, 33]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(values):
    values = np.asarray(values, dtype=float)
    return {'min': float(values.min()), 'q25': float(np.quantile(values, .25)),
            'median': float(np.median(values)), 'q75': float(np.quantile(values, .75)),
            'max': float(values.max()), 'mean': float(values.mean()), 'std': float(values.std())}


def counts(values):
    return {name: int(np.sum(np.asarray(values) == i)) for i, name in enumerate(ORDER)}


def infer(models, x):
    values = []
    for model in models:
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(x), 128):
                logits, _ = model(torch.from_numpy(x[start:start + 128]))
                chunks.append(-logits[:, -1].numpy())
        values.append(np.concatenate(chunks))
    return np.asarray(values)


def correction_inputs(x):
    """Independent explicit reconstruction of the fixed x-only sine correction."""
    bank = np.repeat(x[:, None], 5, axis=1)
    shift = .01 * np.sin(np.pi * np.arange(1, 9) / 9.) ** 2
    columns = 46 + np.arange(8) * 10
    for index, amplitude in enumerate(AMPLITUDES):
        if amplitude:
            bank[:, index, -1, columns] = (x[:, -1, columns].astype(np.float64)
                                          + amplitude * shift).astype(np.float32)
    assert np.array_equal(bank[:, 0], x)
    return bank


def gradients(models, x):
    """Double-precision analytic derivatives checked against centered differences."""
    direction = np.zeros_like(x, dtype=np.float64)
    direction[:, -1, 46 + np.arange(8) * 10] = .01 * np.sin(np.pi * np.arange(1, 9) / 9.) ** 2
    results = []
    for original in models:
        import copy
        model = copy.deepcopy(original).double()
        raw = torch.tensor(x.astype(np.float64), requires_grad=True)
        vector = torch.from_numpy(direction)
        value = -model(raw)[0][:, -1]
        derivative = torch.autograd.grad(value.sum(), raw)[0]
        analytical = (derivative * vector).sum((1, 2)).detach().numpy()
        epsilon = 1e-4
        with torch.no_grad():
            plus = -model(raw + epsilon * vector)[0][:, -1]
            minus = -model(raw - epsilon * vector)[0][:, -1]
            finite = ((plus - minus) / (2 * epsilon)).numpy()
            double_values = value.detach().numpy()
            float_values = -original(torch.from_numpy(x))[0][:, -1].numpy()
        assert np.max(np.abs(analytical - finite)) < 1e-7, 'Input derivative/finite-difference mismatch'
        assert np.max(np.abs(float_values - double_values)) < 2e-6, 'Precision sensitivity exceeds verification tolerance'
        results.append({'analytic_dscore_damplitude': analytical.tolist(),
                        'finite_difference_dscore_damplitude': finite.tolist(),
                        'finite_difference_epsilon_amplitude': epsilon,
                        'max_absolute_derivative_difference': float(np.max(np.abs(analytical - finite))),
                        'max_float32_float64_forward_difference': float(np.max(np.abs(float_values - double_values))),
                        'current_x_gradient_per_meter': derivative[:, -1, 46 + np.arange(8) * 10].detach().numpy().tolist()})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reports/score-diagnosis-2026-10-29'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    natural = Path('runs/presentation-detector-2026-10-29')
    paths = [natural / 'models' / f'action_gru-{seed}.pt' for seed in MEMBERS]
    frozen = json.loads((natural / 'frozen_models.json').read_text())
    freeze_paths = {str(Path(p).resolve()): digest for p, digest in frozen['files_sha256'].items()}
    hashes = {str(p): sha(p) for p in paths}
    for path in paths:
        assert sha(path) == freeze_paths[str(path.resolve())]
    models = [load_model(path) for path in paths]
    config = json.loads((natural / 'protocol.json').read_text())
    test = load_split(natural, 'test', config)
    eligible = test['valid'][:, 5]
    x = test['x'][eligible, :6]
    assert len(x) > 0
    bank = correction_inputs(x)
    scores = infer(models, bank.reshape(-1, 6, 127)).reshape(3, len(x), 5)
    mean_scores = scores.mean(0)
    deltas = scores[:, :, 1] - scores[:, :, 0]
    member_choices = scores.argmax(2)
    ensemble_choice = mean_scores.argmax(1)
    member_agreement = np.all(member_choices == member_choices[0], axis=0)
    probabilities = torch.sigmoid(torch.from_numpy(scores)).numpy().mean(0)
    probability_choice = probabilities.argmax(1)
    response = {'schema': 'dml-offline-response-diagnosis-v1',
                'scope': 'Post-hoc scores on existing inputs only; no hypothetical correction outcomes, no fitting, no new rollout',
                'script_sha256': sha(__file__), 'model_sha256': hashes,
                'natural_test': {'allocated': len(test['seeds']), 'eligible_at_40': int(eligible.sum()),
                                 'seeds': test['seeds'][eligible].tolist(),
                                 'member_best_correction_counts': {str(s): counts(member_choices[i]) for i, s in enumerate(MEMBERS)},
                                 'ensemble_best_correction_counts': counts(ensemble_choice),
                                 'member_disagreement_sources': int((~member_agreement).sum()),
                                 'nominal_score_correlation': np.corrcoef(scores[:, :, 0]).tolist(),
                                 'minus_full_score_delta_correlation': np.corrcoef(deltas).tolist(),
                                 'member_nominal_score_spread': {str(s): summary(scores[i, :, 0]) for i, s in enumerate(MEMBERS)},
                                 'member_minus_full_margin': {str(s): summary(deltas[i]) for i, s in enumerate(MEMBERS)},
                                 'ensemble_minus_full_margin': summary(mean_scores[:, 1] - mean_scores[:, 0]),
                                 'negative_x_preference_among_natural_successes': counts(ensemble_choice[test['y'][eligible] == 0]),
                                 'negative_x_preference_among_natural_failures': counts(ensemble_choice[test['y'][eligible] == 1]),
                                 'mean_probability_argmax_counts': counts(probability_choice),
                                 'mean_probability_argmax_differs_from_mean_logits': int((probability_choice != ensemble_choice).sum()),
                                 'warning': 'Alternative aggregation is a score sensitivity check only; it is not selected or evaluated as a better intervention rule.'},
                'pilot_cohorts': {}, 'input_sha256': test['hashes']}
    for label, path, seeds in [
        ('geometric', Path('runs/mechanism-pilot-2026-10-29/pilot'), range(27010, 27014)),
        ('prospective', Path('runs/score-selection-pilot-2026-10-29/pilot'), range(27110, 27118)),
    ]:
        features, saved = [], []
        for seed in seeds:
            folder = path / f'episode-{seed}'
            with np.load(folder / 'source_inputs.npz', allow_pickle=False) as arrays:
                features.append(arrays['x'])
            with np.load(folder / 'candidate_inputs.npz', allow_pickle=False) as arrays:
                saved.append(arrays['full'])
            for name in ['source_inputs.npz', 'candidate_inputs.npz', 'candidate_manifest.json']:
                response['input_sha256'][str(folder / name)] = sha(folder / name)
        features = np.asarray(features)
        banks = correction_inputs(features)
        for i in range(len(features)):
            assert np.array_equal(banks[i, :, -1, 46:126], np.asarray(saved[i])[:, 1:9].reshape(5, 80))
        prediction = infer(models, banks.reshape(-1, 6, 127)).reshape(3, len(features), 5)
        for i, seed in enumerate(seeds):
            stored = json.loads((path / f'episode-{seed}/candidate_manifest.json').read_text())['scores']
            # Batch grouping can change roundoff; report it, don't silently replace original scores.
            difference = float(np.max(np.abs(prediction[:, i] + np.asarray(stored['member_failure_logits']))))
            assert difference < 2e-6, (seed, difference)
        derivative = gradients(models, features)
        response['pilot_cohorts'][label] = {
            'seeds': list(seeds), 'member_scores': prediction.tolist(),
            'gradients': dict(zip(map(str, MEMBERS), derivative)),
            'ensemble_choices': [ORDER[i] for i in prediction.mean(0).argmax(1)],
            'mean_probability_choices': [ORDER[i] for i in torch.sigmoid(torch.from_numpy(prediction)).numpy().mean(0).argmax(1)],
            'dense_score_probe': 'Existing five amplitude points only; derivatives are offline local score sensitivity, not outcome effects.'}
    for path in paths:
        assert sha(path) == hashes[str(path)]
    (output / 'response.json').write_text(json.dumps(response, indent=2, allow_nan=False) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'dml-score-response-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.8), constrained_layout=True)
    p = np.asarray(response['pilot_cohorts']['prospective']['member_scores'])
    order = np.argsort(AMPLITUDES)
    for i, ax in enumerate(axes.flat):
        for member, seed in enumerate(MEMBERS):
            ax.plot(AMPLITUDES[order], p[member, i, order] - p[member, i, 0], marker='.', label=f'Member {seed}', linewidth=1)
        ax.plot(AMPLITUDES[order], p[:, i, order].mean(0) - p[:, i, 0].mean(), color='black', linewidth=2, label='Mean')
        ax.axhline(0, color='gray', linewidth=.6)
        ax.set_title(str(27110 + i)); ax.set_xticks([-1, 0, 1])
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.supxlabel('Correction amplitude (1 = +1 cm envelope scale; executed peak 9.70 mm)')
    fig.supylabel('Score change from nominal (higher is preferred)')
    fig.suptitle('Frozen member responses — existing prospective inputs; no new rollouts')
    fig.savefig(output / 'member_response.png', dpi=180)
    plt.close(fig)
    print(json.dumps({'output': str(output), 'natural_eligible': int(eligible.sum()),
                      'ensemble_choices': counts(ensemble_choice), 'member_disagreement': int((~member_agreement).sum())}))


if __name__ == '__main__':
    main()
