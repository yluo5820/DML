"""Publish the audited existing-data diagnostic without selecting methods."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    run = root / 'runs/label-coverage-2026-10-31'
    report = root / 'reports/label-coverage-2026-10-31'
    verification = json.loads((report / 'independent-verification.json').read_text())
    assert verification['passed'] and len(verification['coverage']) == 9
    d = json.loads((run / 'analysis/results.json').read_text())
    for src, dest in [(run / 'analysis/results.json', report / 'results.json'),
                      (run / 'supervisor_status.json', report / 'supervisor_status.json')]:
        shutil.copy2(src, dest)
    launch = json.loads((report / 'launch.json').read_text())
    supervisor = json.loads((run / 'supervisor_status.json').read_text())
    launch.update(status='completed_verified', end_utc=supervisor['end_utc'],
                  elapsed_analysis_seconds=d['elapsed_seconds'], verification='independent-verification.json')
    (report / 'launch.json').write_text(json.dumps(launch, indent=2) + '\n')
    names = list(d['coverage'])
    labels = ['Current obs + nominal', 'Obs history + nominal', 'Nominal xyz',
              'Context (11)', 'Context (22)', 'Context (33)',
              'Common input (11)', 'Common input (22)', 'Common input (33)']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), gridspec_kw={'width_ratios': [1, 1.35, 1]})
    x = np.arange(2)
    roles = ['train', 'selection']
    apparent = np.array([d['reliability'][r]['same_half_apparent_gain'] for r in roles]) * 100
    gains = np.array([d['reliability'][r]['opposite_half_gain'] for r in roles]) * 100
    intervals = np.array([d['reliability'][r]['opposite_half_gain_interval'] for r in roles]) * 100
    axes[0].bar(x - .18, apparent, width=.36, color='#ADB5BD', label='Same-half apparent gain')
    axes[0].bar(x + .18, gains, width=.36, color='#176B87', label='Other-half evaluated gain')
    axes[0].errorbar(x + .18, gains, yerr=np.stack([gains-intervals[:, 0], intervals[:, 1]-gains]),
                     fmt='none', ecolor='#222222', capsize=4)
    for i, value in enumerate(gains):
        axes[0].text(i+.18, value/2, f'{value:.1f}', ha='center', color='white', fontweight='bold')
    axes[0].axhline(0, color='#444444', linewidth=.8)
    axes[0].set(xticks=x, xticklabels=['Training\n128 sources', 'Development\n32 sources'],
                ylabel='Success gain over nominal (percentage points)', title='Action effects repeat across futures')
    axes[0].set_ylim(0, 27)
    axes[0].legend(frameon=False, fontsize=8, loc='upper right')
    y = np.arange(len(names))
    ratios = [d['coverage'][name]['distances']['1']['development_median_over_training_median'] for name in names]
    axes[1].scatter(ratios, y, color='#176B87', s=45)
    axes[1].axvline(1, color='#777777', linestyle='--', linewidth=1)
    axes[1].set(yticks=y, yticklabels=labels, xlim=(.85, 1.25),
                xlabel='Median development / training-LOO distance', title='No large distance shift in these views')
    axes[1].invert_yaxis()
    errors = [d['coverage'][name]['transfer']['5']['selection']['mse'] for name in names]
    axes[2].scatter(errors, y, color='#BC572A', s=45)
    baseline = d['effect_transfer_baselines']['training_action_mean']['selection']
    axes[2].axvline(baseline, color='#777777', linestyle='--', linewidth=1, label='Training action-mean predictor')
    axes[2].set(yticks=y, yticklabels=[], xlim=(.11, .15),
                xlabel='Development effect MSE (lower is better)', title='Five-neighbor transfer is weak')
    axes[2].invert_yaxis()
    axes[2].legend(frameon=False, fontsize=8, loc='upper right', bbox_to_anchor=(1, -.10))
    for ax in axes:
        ax.grid(axis='x' if ax is not axes[0] else 'y', alpha=.12)
        ax.set_axisbelow(True)
    fig.suptitle('Repeatable intervention labels; weak cross-state predictability in the tested features', fontsize=15)
    fig.text(.5, .025, 'Existing development data only. Left: privileged simulator-half selector; 95% exploratory intervals resample whole sources.\n'
             'All 35 dependent partitions are averaged within each source. Distance diagnostics are not calibrated OOD tests. No training or new rollouts.',
             ha='center', fontsize=9, color='#444444')
    fig.tight_layout(rect=(0, .12, 1, .93), w_pad=2.3)
    fig.savefig(report / 'comparison.png', dpi=180)
    fig.savefig(report / 'comparison.pdf')
    plt.close(fig)
    train, dev = d['reliability']['train'], d['reliability']['selection']
    lines = ['# Label reliability and state coverage: verified existing-data diagnosis', '',
        '**The labels are noisy but contain repeatable action information. The tested distance measures do not show a large development-to-training shift. Yet nearby feature states often have different action effects.** These findings point toward weak cross-state predictability at the present density and representation, without uniquely distinguishing sparse coverage, missing information or contact-sensitive dynamics.', '',
        'No models were fitted or changed. The analysis uses the same 128 training and 32 reused development banks, five prescribed corrections and eight paired futures. Original test outcomes were not loaded. All nine feature views and both neighbor counts are retained. The preceding fixed-budget experiment remains unchanged.', '',
        '## 1. Action labels repeat across independent continuation halves', '',
        'For each source, enumerate all 35 balanced 4/4 partitions and evaluate both directions. Choose an action using only one half, then measure its gain over nominal on the opposite half. Average these dependent comparisons inside the source before cohort summaries or bootstrapping. This privileged selector uses simulator outcomes at the query state; it is not the learned critic, a deployable intervention method or a true optimum.', '',
        '| Reliability diagnostic | Training (128 sources) | Development (32 sources) |',
        '|---|---:|---:|']
    for label, key, scale, digits in [
        ('Opposite-half gain (percentage points)', 'opposite_half_gain', 100, 2),
        ('Same-half apparent gain (percentage points)', 'same_half_apparent_gain', 100, 2),
        ('Selection optimism (percentage points)', 'optimism_gap', 100, 2),
        ('Exact selected-action agreement (%)', 'exact_choice_agreement', 100, 2),
        ('Either half ties an action pair (%)', 'either_half_tie_fraction', 100, 2),
        ('Strict sign agreement when both nonzero (%)', 'strict_agreement_both_nonzero', 100, 2),
        ('Estimated variance / observed squared effects (%)', 'estimated_variance_fraction', 100, 2)]:
        lines.append(f'| {label} | {train[key]*scale:.{digits}f} | {dev[key]*scale:.{digits}f} |')
    for label, key, field, scale in [('Opposite-half pair concordance (%)', 'opposite_half_concordance', 'mean', 100),
                                    ('Median eight-future effect SE (percentage points)', 'effect_standard_error', 'median', 100),
                                    ('Half correlation after action-mean removal', 'action_centered_half_effect_correlation', 'mean', 1)]:
        lines.append(f'| {label} | {train[key][field]*scale:.3f} | {dev[key][field]*scale:.3f} |')
    lines += ['',
        'The source-bootstrap 95% interval for opposite-half gain is **[+8.30,+17.29] percentage points** on training and **[+3.21,+17.19]** on development. The corresponding means are +12.66 and +9.52 points. These exploratory intervals reflect the existing source cohorts; the overlapping partitions are not treated as independent samples and cohorts are not pooled.', '',
        'Exact preferred-action agreement is lower than pair-ranking agreement because many empirical half estimates tie. Concordance uses 116 training and 28 development sources with at least one informative half comparison, excludes evaluation-half tied pairs, and gives prediction ties half credit. There are 53,129 / 12,365 repeated directed unequal-target pair comparisons and 13,865 / 3,329 prediction ties (training/development). Strict sign agreement uses 19,632 / 4,518 unordered pair-partition cases where both halves are nonzero. These are repeated diagnostic denominators, not independent observations. All 128/32 sources remain in gain and error summaries.', '',
        'Action-effect correlation persists after subtracting each action’s across-source half-specific mean: about 0.596 training and 0.689 development, averaged over partitions. This supports state-specific repeatable structure beyond a single common correction bias. It does not show that the current score-visible features capture that structure.', '',
        '## 2. Finite-future noise matters, but does not account for all observed effect variation', '',
        'For each correction, compute paired success differences per future, then estimate variance of the eight-future mean as sample variance divided by eight. Pairing is essential because candidate and nominal continuations share random streams. The mean estimated variance is 0.02557809 training and 0.02207729 development; observed mean squared effects are 0.10391235 and 0.11889648. Their differences, 0.07833426 and 0.09681920, estimate the true effect second moment under the stated independence assumptions.', '',
        'Thus finite-future variance contributes an estimated 25% / 19% of observed squared effects on average. This is not a per-label confidence score or a variance decomposition across hidden states. Individual effect standard errors remain large: medians 16.37 / 12.50 percentage points. Zero sample variance occurs for 145/512 training and 40/128 development correction labels; eight identical draws do not establish zero population uncertainty. The audit verifies the variance estimate both from paired samples and from exhaustive balanced-half disagreement.', '',
        'The same-half selection advantage exceeds opposite-half advantage by 9.43 / 11.48 points. This illustrates finite-sample selection optimism for this four-future selector; it is not an estimate of the exact optimism of the separately trained eight-future critic.', '',
        '## 3. Development states are not broadly farther away under these metrics', '',
        'Raw views use training-only standardization. Frozen context/common-input views retain their original model scales. Distances are RMS Euclidean. Training references exclude the query state (127 neighbors available), while development has 128 references; this small asymmetry favors development proximity. The empirical training 95th percentile is a descriptive threshold, not a calibrated OOD test.', '',
        '| View | Median 1-NN distance ratio (dev/train LOO) | Dev above train 1-NN p95 | Median mean-5-NN ratio | Dev above train mean-5-NN p95 |',
        '|---|---:|---:|---:|---:|']
    for name in names:
        a, b = d['coverage'][name]['distances']['1'], d['coverage'][name]['distances']['5']
        lines.append(f"| {name} | {a['development_median_over_training_median']:.3f} | {a['development_above_training_p95']}/32 | {b['development_median_over_training_median']:.3f} | {b['development_above_training_p95']}/32 |")
    lines += ['',
        'Nearest-distance median ratios range from 0.936 to 1.177, and only 1–3 of 32 development states exceed each view’s training nearest-distance 95th percentile. This gives little support to a severe broad distance shift as the sole explanation of the critic’s gap. It does not establish dense coverage of decision boundaries, physical-state equivalence or sufficient observability.', '',
        'No exact train/train or development/train duplicates occur in any tested view. The raw history view omits ten training-constant coordinates; none drifts on development. Depending on view, 5–26 development states have some coordinate outside the training range, but only about 2.4–4.5% of coordinate entries do. High-dimensional range violations alone are therefore not evidence that those entire states are out of distribution.', '',
        '## 4. Feature proximity does not reliably preserve action effects', '',
        'Fixed 1/5-neighbor mean-effect transfer uses only training labels; training queries exclude themselves. This is a descriptive smoothness probe, not a tuned new method. Baselines are zero effects (MSE 0.10391235 training / 0.11889648 development) and the training action-wise mean (0.10183690 training LOO / 0.11861444 development). No view or k is selected for deployment.', '',
        '| View | Train LOO 1-NN MSE | Train LOO 5-NN MSE | Dev 1-NN MSE | Dev 5-NN MSE | Dev noise-corrected 1-NN MSE | Dev noise-corrected 5-NN MSE |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name in names:
        c = d['coverage'][name]['transfer']; a, b = c['1'], c['5']
        vals = [a['train']['mse'], b['train']['mse'], a['selection']['mse'], b['selection']['mse'],
                a['selection']['noise_corrected_mse'], b['selection']['noise_corrected_mse']]
        lines.append('| '+name+' | '+' | '.join(f'{v:.6f}' for v in vals)+' |')
    lines += ['',
        'All nine 1-neighbor development predictors and all nine 5-neighbor training-LOO predictors are worse than the action-mean comparator. Seven of nine 5-neighbor development views are also worse. The nominal-xyz and common-input-33 views show small descriptive advantages; all views are retained and neither is promoted as a selected method.', '',
        'Subtracting estimated target and neighbor-mean Monte Carlo variance leaves substantial mismatch. This suggests that noisy labels alone do not explain the poor agreement between neighboring states under these feature metrics. The subtraction assumes independent streams across sources, retains signed estimates and is not proof of irreducible ambiguity. Nearest neighbors may still be too far apart along contact-sensitive dimensions, or the metric may miss the relevant geometry.', '',
        '| View | Distance–absolute-model error Spearman | Distance–relative-model error Spearman |',
        '|---|---:|---:|']
    for name in names:
        c = d['coverage'][name]['error_distance_spearman']
        lines.append(f"| {name} | {c['absolute']:.3f} | {c['relative']:.3f} |")
    lines += ['',
        'The error–distance associations have mixed signs (absolute −0.346 to +0.326; relative −0.318 to +0.287). With only 32 development sources and several descriptive views, they do not support a consistent “farther states cause the errors” explanation. No significance tests or favorable-view selection were used.', '',
        '## Interpretation and next proposed step', '',
        'The intervention family contains repeatable within-snapshot effects. The unresolved step is learning a state-to-action-effect relation that transfers. This is the distinction between estimating success at a restored simulator snapshot and predicting it from the score-visible history. Strong same-state label reliability does not guarantee smoothness or identifiability in a chosen representation.', '',
        'The strongest next small study is a matched test of task-relevant state–action geometry: for example, explicit gripper-to-object and planned-action-to-object relationships using the already available observations, with an information/capacity-matched control. This is a hypothesis to test, not a demonstrated fix. The current evidence gives less reason to spend the next budget solely on more futures per existing state; more distinct states may still be needed to resolve contact-sensitive regions. Use the geometry study to inform that collection decision. No new training, representation change or simulation is launched by this diagnostic.', '',
        '## Verification and artifacts', '',
        f"Analysis took {d['elapsed_seconds']:.2f} seconds locally using existing arrays and records, under a ten-minute cap. Frozen revision: `{launch['revision']}`. Five synthetic checks passed. All 160 original receipts, 6,400 branch outcomes, bank inputs, candidate/future ordering, compact arrays and immutable input identities were checked. The independent audit enumerated all 70 directed half splits, reconstructed source gains and bootstrap intervals, checked the variance identity, rebuilt all nine distance matrices and neighbor errors, and verified the six frozen models against prediction arrays. No old test outcomes were loaded.", '',
        '- [Protocol](PROTOCOL.md)', '- [Comparison figure](comparison.png)', '- [Full numerical results](results.json)',
        '- [Independent audit](independent-verification.json)', '- [Engineering checks](engineering-checks.log)',
        '- [Launch record](launch.json)', '',
        'Per-source effects, uncertainty estimates, distances, neighbor identities and errors are preserved under `runs/label-coverage-2026-10-31/analysis`. Earlier results and models are unchanged.']
    (report / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
