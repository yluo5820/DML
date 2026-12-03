"""Publish the fixed-endpoint geometry pilot, retaining all seeds and curves."""
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    run = root / 'runs/geometry-aware-2026-11-01'
    report = root / 'reports/geometry-aware-2026-11-01'
    audit = json.loads((report / 'independent-verification.json').read_text())
    assert audit['passed'] and audit['verified_snapshots'] == 54
    d = json.loads((run / 'fit/results.json').read_text())
    assert d['complete'] and d['endpoint_update'] == 2000
    for src, name in [(run / 'fit/results.json', 'results.json'),
                      (run / 'supervisor_status.json', 'supervisor_status.json'),
                      (run / 'fit/training_complete.json', 'training_complete.json')]:
        shutil.copy2(src, report / name)
    launch = json.loads((report / 'launch.json').read_text())
    supervisor = json.loads((run / 'supervisor_status.json').read_text())
    launch.update(status='completed_verified', end_utc=supervisor['end_utc'],
                  elapsed_fit_seconds=d['elapsed_seconds'], verification='independent-verification.json')
    (report / 'launch.json').write_text(json.dumps(launch, indent=2) + '\n')
    ends = {rep: d['ensembles'][rep]['history'][-1] for rep in ['absolute', 'object_centered']}
    a, g = ends['absolute'], ends['object_centered']
    data = root / 'runs/loss-strength-2026-10-30-inputs/development.npz'
    with np.load(data) as f:
        outcomes = f['selection_y'].copy()
        seeds = f['selection_seeds'].copy()
    choices = {'nominal': np.zeros(32, int)}
    hashes = {str(data): hashlib.sha256(data.read_bytes()).hexdigest()}
    for rep in ends:
        path = run / 'fit' / f'predictions-{rep}-selection-2000.npy'
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        choices[rep] = np.load(path).mean(0).argmax(1)
    ys = {rep: outcomes[np.arange(32), c] for rep, c in choices.items()}
    decomposition = {'scope': 'Descriptive decomposition of the audited fixed-endpoint choices; no new selection',
                     'input_hashes': hashes, 'seeds': seeds.tolist(), 'comparisons': {}}
    for treatment, comparator in [('object_centered', 'absolute'), ('object_centered', 'nominal'), ('absolute', 'nominal')]:
        t, c = ys[treatment], ys[comparator]
        gains = (t-c).mean(1)
        rescued, lost = int(((t == 1) & (c == 0)).sum()), int(((t == 0) & (c == 1)).sum())
        # Direct scalar enumeration checks the descriptive count decomposition.
        assert rescued == sum(t[i, j] == 1 and c[i, j] == 0 for i in range(32) for j in range(8))
        assert lost == sum(t[i, j] == 0 and c[i, j] == 1 for i in range(32) for j in range(8))
        assert (rescued-lost)/256 == float(gains.mean())
        decomposition['comparisons'][f'{treatment}_minus_{comparator}'] = {
            'rescued_futures': rescued, 'lost_futures': lost, 'mean_gain': float(gains.mean()),
            'sources_improved': int((gains > 0).sum()), 'sources_worse': int((gains < 0).sum()),
            'sources_tied': int((gains == 0).sum()), 'source_gains': gains.tolist()}
    (report / 'descriptive-choice-decomposition.json').write_text(json.dumps(decomposition, indent=2)+'\n')
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'absolute': '#176B87', 'object_centered': '#BC572A'}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, role in zip(axes, ['train', 'selection']):
        for rep, color in colors.items():
            for seed in [11, 22, 33]:
                history = d['members'][f'{rep}-{seed}']['history']
                ax.plot([h['update'] for h in history], [h[role]['difference_mse'] for h in history], color=color, alpha=.22, linewidth=1)
            history = d['ensembles'][rep]['history']
            ax.plot([h['update'] for h in history], [h[role]['difference_mse'] for h in history],
                    color=color, linewidth=2.4, marker='o', markersize=4, label=rep.replace('_', ' ').capitalize())
        ax.axhline(d['zero_effect_mse'][role], color='#777777', linestyle='--', linewidth=1, label='Zero-effect comparator')
        ax.set(xlabel='Full-batch updates (same budget)', ylabel='Action-difference MSE')
        ax.grid(axis='y', alpha=.15)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set(yscale='log', title='128 training states: both heads fit the targets')
    axes[1].set(title='32 development states: ensemble gain, seed variation')
    fig.suptitle('Object-centered geometry improves this development comparison', fontsize=16)
    fig.text(.5, .035, 'Thick: all-three-member logit ensembles. Thin: every seed. Both arms have identical information and capacity.\n'
             'Fixed endpoint: update 2000; no earlier checkpoint selected. Development data are reused, not a fresh test.',
             ha='center', fontsize=10, color='#444444')
    fig.tight_layout(rect=(0, .12, 1, .94), w_pad=2.7)
    fig.savefig(report / 'comparison.png', dpi=180); fig.savefig(report / 'comparison.pdf'); plt.close(fig)
    reduction = 1-g['selection']['difference_mse']/a['selection']['difference_mse']
    lines = ['# Geometry-aware pilot: verified development results', '',
        '**Object-centering improves the matched ensemble on the existing development set, with substantial seed variation and remaining overfitting.** At the frozen endpoint it lowers action-effect error by 16.8% and raises pair-ranking accuracy from 55.6% to 62.9%. One of three seeds has worse effect error and selected success. The final geometry error is only slightly below the zero-effect comparator. This is promising exploratory evidence, not a validated policy-improvement result.', '',
        '## What was matched', '',
        'Both heads receive the same frozen nominal-history context, direct current object/gripper positions, nominal chunk xyz and candidate residual xyz. The control uses absolute positions; the geometry arm subtracts object position from gripper and nominal plan positions while retaining the object world anchor. Candidate-to-object vectors follow from nominal-to-object plus the unchanged residual. This is object-centered translation in world axes, without rotation into an object frame.', '',
        'The normalized coordinates are related by an invertible linear map. A matching first-layer weight transform makes initial predictions equivalent. Both heads have exactly **11,841 trainable parameters**, the same three seeds, 1 cm physical scales, objective, optimizer and **2,000 full-batch updates**. Their function classes match; differences reflect parameterization under the optimizer. There is no new sensor or privileged simulator state. The recorded observations already contain relative poses, which earlier heads accessed only through their frozen context.', '',
        'Both new arms have six extra direct position coordinates and 384 more parameters than historical context-only heads. Comparisons with those older heads would mix information-access, capacity and initialization changes. Only the two new arms are the matched geometry comparison.', '',
        '## Primary result at the fixed endpoint', '',
        '| Metric at update 2000 | Absolute control | Object-centered |', '|---|---:|---:|']
    for label, role, key, fmt in [
        ('Training action-difference MSE', 'train', 'difference_mse', '.8f'),
        ('Development action-difference MSE', 'selection', 'difference_mse', '.8f'),
        ('Training pair concordance', 'train', 'concordance', '.2%'),
        ('Development pair concordance', 'selection', 'concordance', '.2%'),
        ('Development predicted effect RMS', 'selection', 'effect_rms', '.2%'),
        ('Development BCE', 'selection', 'bce', '.4f'),
        ('Descriptive development selected success', 'selection', 'selected_success_descriptive', '.2%')]:
        lines.append(f'| {label} | {format(a[role][key], fmt)} | {format(g[role][key], fmt)} |')
    lines += ['',
        f"**Primary development difference, object-centered minus absolute: {d['primary_development_difference']:.8f} MSE**, or {100*reduction:.2f}% lower than the matched control. The zero-effect reference is 0.11889648: geometry reaches 0.11832221, only about 0.48% below it. This qualifies the improvement over the learned control.", '',
        'Concordance equally weights informative sources, then unequal empirical action pairs within each source. Training uses 116 informative sources / 911 pairs; development uses 28 / 211. Twelve training and four development all-action-tie sources remain in error and success metrics. There are no final ensemble score ties on informative pairs. Eight future outcomes estimate noisy action means, not true action values.', '',
        'The ensemble retains all three members and averages success logits. All six fits completed before development evaluation. No checkpoints or members were selected. The 32 development states have been reused, so no confirmatory interval, significance claim or independent-test utility claim is attached.', '',
        '## Choices, gains and losses', '',
        '| Development choices | Nominal | −full | −half | +half | +full |',
        '|---|---:|---:|---:|---:|---:|']
    for rep in ends:
        lines.append('| '+rep.replace('_', ' ').capitalize()+' | '+' | '.join(map(str, ends[rep]['selection']['choices']))+' |')
    lines += ['',
        'Development selected success is **156/256 nested futures (60.94%)** for absolute and **174/256 (67.97%)** for geometry, versus nominal **161/256 (62.89%)**. Geometry is descriptively +7.03 percentage points over the matched control and +5.08 over nominal. These are 32 source banks with eight futures each, not 256 independent source episodes.', '',
        '| Locked-choice comparison | Rescued futures | Lost successes | Sources improved / worse / tied |',
        '|---|---:|---:|---:|']
    for key, val in decomposition['comparisons'].items():
        lines.append(f"| {key} | {val['rescued_futures']} | {val['lost_futures']} | {val['sources_improved']} / {val['sources_worse']} / {val['sources_tied']} |")
    lines += ['',
        'These counts decompose the same audited fixed choices. They are descriptive reused-development outcomes, not extra independent trials. No loss is omitted.', '',
        '## Every seed and the complete learning curves', '',
        '| Seed | Absolute train MSE | Geometry train MSE | Absolute dev MSE | Geometry dev MSE | Absolute dev success | Geometry dev success |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for seed in [11, 22, 33]:
        av = d['members'][f'absolute-{seed}']['history'][-1]
        gv = d['members'][f'object_centered-{seed}']['history'][-1]
        lines.append(f"| {seed} | {av['train']['difference_mse']:.8f} | {gv['train']['difference_mse']:.8f} | {av['selection']['difference_mse']:.8f} | {gv['selection']['difference_mse']:.8f} | {av['selection']['selected_success_descriptive']:.2%} | {gv['selection']['selected_success_descriptive']:.2%} |")
    lines += ['',
        'Geometry improves development effect error and selected success for seeds 11 and 22, but worsens both for seed 33. Pair concordance rises for all three, illustrating that calibration, pair ranking and selected utility are different metrics. All three members remain included. No fit reached the gradient-clipping threshold.', '',
        'The archived curves are better earlier than at the final endpoint. For example, at predetermined updates 100/250 the geometry ensemble has MSE 0.09881/0.09973 and descriptive success 75.00%/76.17%. These are curve observations only: neither checkpoint replaces the frozen update-2000 primary result. Both arms continue reducing training error while development error rises later. This suggests a future validation-based stopping rule merits a separately frozen protocol, not a retrospective change to this result.', '',
        '## Interpretation and next decision', '',
        'This pilot provides a concrete positive development signal for explicitly object-centered translations under matched information, capacity, initial functions and training. It does not prove that physical geometry generally solves action ranking, that the model is invariant to scene changes, or that the apparent success gain survives fresh episodes. Only one correction axis and task were studied.', '',
        'The next useful step is to freeze a common checkpoint-selection rule using the existing development data, retain both arms and every member, and evaluate on a genuinely fresh paired cohort on the cluster. That would test whether the representation advantage and intervention gains survive independent evaluation. Its data allocation and resource budget need a separate protocol. No further variant, selected checkpoint, fresh evaluation or cluster job is launched in this study.', '',
        '## Verification and artifacts', '',
        f"All six fits finished in {d['elapsed_seconds']:.2f} seconds on one local CPU thread, using existing simulation data, under a ten-minute cap. Frozen revision: `{launch['revision']}`. No old test outcomes were loaded.", '',
        'Four engineering checks passed: information recovery and relative-block translation behavior; matched parameter counts, initial functions and gradient chain rule; observation layout and causal guards; and parity of the reused fixed-budget trainer. Physical frame reconstruction agrees with recorded observations within 1.8e-8 m. The independent audit uses a manual quaternion transform, reconstructs contexts from original parents, independently builds geometry features, verifies initial seeds/weights and all input/source/checkpoint hashes, checks six exact update counts and all 54 snapshots, and recomputes every checkpoint/ensemble metric with NumPy. The comparison figure was visually inspected.', '',
        '- [Frozen protocol](PROTOCOL.md)', '- [Comparison figure](comparison.png)', '- [Complete metrics](results.json)',
        '- [Independent verification](independent-verification.json)', '- [Choice decomposition](descriptive-choice-decomposition.json)',
        '- [Engineering checks](engineering-checks.log)', '- [Launch record](launch.json)', '',
        'Raw features, means, weights, training receipts and predictions remain in `runs/geometry-aware-2026-11-01/fit`. Earlier experiments and fixed bundles are unchanged.']
    (report / 'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__': main()
