"""Selection rules and paired evaluation, kept separate from detector fitting."""
import numpy as np


def choose_configurations(reports):
    if set(reports) != {600,3000,10000}:
        raise ValueError('Expected all three training budgets')
    rows = []
    reference = reports[600]
    for budget, report in sorted(reports.items()):
        if (report.get('evaluation_split') != 'model_selection_validation'
                or report['test_episode_seeds'] != reference['test_episode_seeds']
                or report['training']['seeds'] != [11,22,33]):
            raise ValueError('Configuration selection requires matched validation episodes and all seeds')
        auc = [report['monitoring'][f'RND_{s}']['failure_AUROC'] for s in [11,22,33]]
        if any(v is None or not np.isfinite(v) for v in auc):
            raise ValueError('Validation cohort cannot identify failure AUROC')
        rows.append({'method':'RND','budget':budget,'failure_AUROC':float(np.mean(auc)),
                     'selection_success':float(np.mean([report['decisions']['scorers'][f'RND_{s}']['selection_success']
                                                        for s in [11,22,33]]))})
    auc = reference['monitoring']['diffusion_loss']['failure_AUROC']
    if auc is None or not np.isfinite(auc):
        raise ValueError('Validation cohort cannot identify failure AUROC')
    rows.insert(0, {'method':'diffusion_loss','budget':None,'failure_AUROC':auc,
                   'selection_success':reference['decisions']['scorers']['diffusion_loss']['selection_success']})
    if any(not np.isfinite(r['selection_success']) for r in rows):
        raise ValueError('Nonfinite validation utility')
    # Stable max implements the frozen tie order: diffusion loss, then smaller budget.
    return {'candidates':rows, 'by_monitoring':max(rows,key=lambda r:r['failure_AUROC']),
            'by_utility':max(rows,key=lambda r:r['selection_success']),
            'training_seed_handling':'Average validation metrics across all three seeds; never choose a seed'}


def chosen_outcomes(records, method):
    scores = ['diffusion_loss'] if method == 'diffusion_loss' else [f'RND_{s}' for s in [11,22,33]]
    groups = {}
    for row in records:
        groups.setdefault(row['source_episode_id'],[]).append(row)
    episodes = sorted(groups)
    outcomes = []
    for episode in episodes:
        bank = groups[episode]
        if len(bank) != 6 or len({r['state_id'] for r in bank}) != 1:
            raise ValueError('Expected one complete six-candidate bank per episode')
        values = []
        for score in scores:
            if any(not np.isfinite(row['scores'][score]) for row in bank):
                raise ValueError('Nonfinite candidate score')
            best = min(bank, key=lambda r:(-r['scores'][score],r['family']!='nominal',r['candidate_id']))
            values.append(float(best['success']))
        outcomes.append(values)
    return episodes, np.asarray(outcomes)


def compare_choices(raw_by_budget, choices, repetitions=2000):
    selected = {}
    reference = None
    for name in ['by_monitoring','by_utility']:
        choice = choices[name]
        budget = choice['budget'] or 600
        episodes, outcomes = chosen_outcomes(raw_by_budget[budget]['branch_records'],choice['method'])
        if reference is not None and episodes != reference:
            raise ValueError('Paired evaluation requires the same episodes')
        reference = episodes
        selected[name] = outcomes
    delta = selected['by_utility'].mean(axis=1)-selected['by_monitoring'].mean(axis=1)
    rng = np.random.default_rng(2026)
    boot = np.mean(delta[rng.integers(0,len(delta),(repetitions,len(delta)))],axis=1)
    return {'episodes':reference,'episode_success':{k:v.tolist() for k,v in selected.items()},
            'mean_success':{k:float(v.mean()) for k,v in selected.items()},
            'success_by_training_seed':{k:v.mean(axis=0).tolist() for k,v in selected.items()},
            'utility_minus_monitoring':float(delta.mean()),
            'paired_episode_bootstrap_95pct':np.quantile(boot,[.025,.975]).tolist(),
            'bootstrap_repetitions':repetitions,
            'uncertainty_scope':'Episode uncertainty conditional on the three fitted seeds, not population training-seed uncertainty'}
