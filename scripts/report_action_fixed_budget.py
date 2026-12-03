"""Render the verified fixed-endpoint diagnostic without selecting checkpoints."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    run = root / 'runs/action-fixed-budget-2026-10-31'
    report = root / 'reports/action-fixed-budget-2026-10-31'
    audit = json.loads((report / 'independent-verification.json').read_text())
    assert audit['passed'] and audit['snapshots_verified'] == 54
    d = json.loads((run / 'fit/results.json').read_text())
    assert d['complete'] and d['endpoint_update'] == 2000
    for src, dst in [(run / 'fit/results.json', report / 'results.json'),
                     (run / 'supervisor_status.json', report / 'supervisor_status.json'),
                     (run / 'fit/training_complete.json', report / 'training_complete.json')]:
        shutil.copy2(src, dst)
    ends = {rep: d['ensembles'][rep]['history'][-1] for rep in ['absolute', 'relative']}
    a, r = ends['absolute'], ends['relative']
    colors = {'absolute': '#176B87', 'relative': '#BC572A'}
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, role in zip(axes, ['train', 'selection']):
        for rep, color in colors.items():
            for seed in [11, 22, 33]:
                h = d['members'][f'{rep}-{seed}']['history']
                ax.plot([v['update'] for v in h], [v[role]['difference_mse'] for v in h],
                        color=color, alpha=.20, linewidth=1)
            h = d['ensembles'][rep]['history']
            ax.plot([v['update'] for v in h], [v[role]['difference_mse'] for v in h],
                    color=color, marker='o', markersize=4, linewidth=2.4, label=rep.capitalize())
        ax.axhline(d['zero_effect_mse'][role], color='#777777', linestyle='--', linewidth=1,
                   label='Zero-effect comparator')
        ax.set(xlabel='Full-batch updates (same budget)', ylabel='Action-difference MSE')
        ax.grid(axis='y', alpha=.15)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set(yscale='log', title='128 training states: targets can be fitted')
    axes[1].set(title='32 development states: fit does not transfer')
    fig.suptitle('Equal training budget exposes a training–development gap', fontsize=16)
    fig.text(.5, .035, 'Thick lines: all-three-member logit ensembles. Thin lines: every individual member.\n'
             'Fixed endpoint: update 2000. Development checkpoints were not selected; this is not a fresh test.',
             ha='center', fontsize=10, color='#444444')
    fig.tight_layout(rect=(0, .12, 1, .94), w_pad=3)
    fig.savefig(report / 'comparison.png', dpi=180)
    fig.savefig(report / 'comparison.pdf')
    plt.close(fig)
    launch = json.loads((report / 'launch.json').read_text())
    supervisor = json.loads((run / 'supervisor_status.json').read_text())
    launch.update(status='completed_verified', end_utc=supervisor['end_utc'],
                  elapsed_fit_seconds=d['elapsed_seconds'], verification='independent-verification.json')
    (report / 'launch.json').write_text(json.dumps(launch, indent=2) + '\n')
    lines = ['# Fixed-budget full-training study: verified results', '',
        '**The relative-action head can fit the full training banks and learns different actions across states, but its strong training ranking does not transfer to development.** This resolves the previous uncertainty about whether the full training targets could be fitted under the chosen capacity. It does not identify a unique cause of the generalization gap or establish improved deployment success.', '',
        '## Matched comparison and fixed endpoint', '',
        'Six fits: two representations × three original seeds, using the existing 128 training sources and 32 development sources. Each head has 11,457 trainable parameters, the same frozen nominal-history context, information and 1 cm scales. Initial predictions are equivalent by a first-layer change of basis. Each receives exactly 2,000 full-batch updates with AdamW lr 1e-3, zero weight decay, clip norm 5 and BCE plus unit-weight action-difference loss. No parent, feature normalizer or policy is retrained.', '',
        'The endpoint is update 2000 for every fit. All six training receipts were sealed before accessing development outcomes. Nine predetermined checkpoints per fit were evaluated afterward; none was selected. All three members remain in each logit ensemble. The prior early-stopped study is preserved. This recipe changes learning rate, regularization, batching and duration relative to that main study, so historical changes cannot be attributed only to removing early stopping.', '',
        '## Final ensemble results', '',
        '| Metric at update 2000 | Absolute | Relative |', '|---|---:|---:|']
    for label, role, key, fmt in [
        ('Training action-difference MSE', 'train', 'difference_mse', '.8f'),
        ('Development action-difference MSE', 'selection', 'difference_mse', '.8f'),
        ('Training concordance', 'train', 'concordance', '.2%'),
        ('Development concordance', 'selection', 'concordance', '.2%'),
        ('Training predicted effect RMS', 'train', 'effect_rms', '.2%'),
        ('Development predicted effect RMS', 'selection', 'effect_rms', '.2%'),
        ('Development BCE', 'selection', 'bce', '.4f'),
        ('Descriptive development selected success', 'selection', 'selected_success_descriptive', '.2%')]:
        lines.append(f'| {label} | {format(a[role][key], fmt)} | {format(r[role][key], fmt)} |')
    lines += ['',
        f"**Primary training contrast, relative minus absolute: {d['primary_training_difference']:.8f} MSE.** Relative final training error is about {a['train']['difference_mse']/r['train']['difference_mse']:.2f} times smaller. Zero-effect MSE is {d['zero_effect_mse']['train']:.8f} on training and {d['zero_effect_mse']['selection']:.8f} on development. Both final development errors exceed the zero-effect comparator. This is evidence of fitting empirical training effects without reliable transfer, not a failure to reduce training error.", '',
        'Concordance gives each informative source equal weight, then averages its action pairs with unequal empirical success means. Training has 116 informative sources and 911 unequal-mean pairs; development has 28 and 211. Twelve training and four development all-action-tie sources are excluded only from concordance, and retained in error/success metrics. No predicted-score ties occur on informative pairs at the final ensemble endpoint. These are noisy eight-future action estimates, not true optimal-action labels.', '',
        '## The negative-x collapse is not fixed by the architecture', '',
        '| Final development choices (32 states) | Nominal | −full | −half | +half | +full |',
        '|---|---:|---:|---:|---:|---:|']
    for rep in ['absolute', 'relative']:
        lines.append('| ' + rep.capitalize() + ' | ' + ' | '.join(map(str, ends[rep]['selection']['choices'])) + ' |')
    lines += ['',
        'The prior relative model chose full negative-x on all 32 development states. Under this fixed-budget recipe it chooses full negative-x on 14, and uses all five options. On training it also uses all five options. Thus that collapse is not an unavoidable restriction of this head/input parameterization. A varied choice distribution alone does not demonstrate correct rankings: relative development concordance is only 49.66%.', '',
        'Descriptive development selected success is **175/256 nested futures (68.36%)** for absolute and **163/256 (63.67%)** for relative, against nominal **161/256 (62.89%)**. These are only 32 source states, not 256 independent episodes. The apparent +5.47 and +0.78 percentage-point gains are exploratory summaries on reused development data; no confirmatory interval, checkpoint/member selection or held-out utility claim is made. The relative-minus-absolute descriptive success difference is −4.69 points.', '',
        'The fixed curves show development action-effect error initially declining and later rising while training error keeps falling. The report retains the predetermined endpoint; an attractive earlier checkpoint is not substituted. Development BCE also becomes large, indicating poor probability predictions alongside the ranking gap.', '',
        '## Every member at the fixed endpoint', '',
        '| Representation / seed | Training MSE | Development MSE | Development concordance | Descriptive development success |',
        '|---|---:|---:|---:|---:|']
    for key, value in d['members'].items():
        h = value['history'][-1]
        lines.append(f"| {key} | {h['train']['difference_mse']:.8f} | {h['selection']['difference_mse']:.8f} | {h['selection']['concordance']:.2%} | {h['selection']['selected_success_descriptive']:.2%} |")
    lines += ['',
        'Each of the three relative members fits training effects better than its matched absolute member, and each has worse final development action-difference MSE. One gradient update clipped in absolute seeds 11 and 22; none clipped in absolute 33 or any relative fit. The threshold and optimizer settings were identical. Equal settings in different coordinate systems still imply different function-space updates; this is the intended parameterization comparison.', '',
        '## What this changes in the research program', '',
        'We now have a concrete training–development gap under a fixed recipe, with enough fitting capacity to reproduce the empirical training rankings. Continuing to train longer is not supported as the remedy. The result does not prove that the whole intervention-supervision approach fails, or distinguish sparse state coverage from noisy eight-future labels or insufficient score-visible information.', '',
        'The next proposed diagnostic should examine the reliability of action-effect labels across existing continuation halves and coverage in the available input representation. That can inform whether a subsequent controlled experiment needs more distinct states, more futures per state, or different accessible state features. It should remain separate from a new optimizer or a broader candidate space. This report launches no follow-up or fresh test. Any later utility claim requires a newly frozen evaluation.', '',
        '## Verification and resource use', '',
        f"All six planned fits completed in {d['elapsed_seconds']:.2f} seconds on one local CPU thread, under a ten-minute supervisor cap. The expensive simulation data were reused; no GPU or new rollouts were needed. Frozen source revision: `{launch['revision']}`.", '',
        'Six engineering checks passed, including exact parity of the new loop with the previous full-batch trainer on a short synthetic case, fixed-endpoint retention and preservation of initial states. The independent audit reconstructed features from raw arrays and original parent models, verified training-only normalizers, causal inputs, initial-function equivalence, complete IDs, source/config/input/weight hashes, all six 2,000-update receipts and all 54 snapshots. It recomputed all checkpoint and ensemble metrics through a separate NumPy forward pass and checked saved predictions. The old test set was not loaded.', '',
        '- [Frozen protocol](PROTOCOL.md)', '- [Comparison figure](comparison.png)',
        '- [All checkpoint/member metrics](results.json)', '- [Independent verification](independent-verification.json)',
        '- [Training completion receipt](training_complete.json)', '- [Engineering checks](engineering-checks.log)',
        '- [Launch record](launch.json)', '',
        'Raw weights, training receipts and predictions remain in `runs/action-fixed-budget-2026-10-31/fit`. Earlier studies are unchanged.']
    (report / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
