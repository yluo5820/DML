#!/usr/bin/env python3
"""Supplemental random-choice diagnostic; keeps the frozen pilot unchanged."""
import json
from pathlib import Path

import numpy as np

from run_branch_supervision_pilot import bootstrap, dataset, digest, read


def main():
    root = Path('reports/branch-supervision-pilot-2026-10-28')
    result, protocol, inputs = [read(root / name) for name in ('result.json', 'protocol.json', 'inputs.json')]
    score_path = 'runs/ice-cached-scores/test-scores-600/raw_scores.json'
    context_path = 'runs/ice-cached-contexts/source_contexts.json'
    for path in (score_path, context_path):
        if digest(path) != inputs['files'][path]:
            raise ValueError('Input changed since the frozen pilot')
    data = dataset(read(score_path), read(context_path)['test'], result['test_episodes'])
    outcomes = data['y']
    random_success = outcomes.mean(axis=1)
    comparisons = {
        'diffusion_loss_minus_random': bootstrap(np.asarray(result['policy_only_baselines']['diffusion_loss']['episode_success']) - random_success, protocol),
        'random_minus_nominal': bootstrap(random_success - outcomes[:, 0], protocol),
    }
    for arm, summary in result['summaries'].items():
        comparisons[arm + '_minus_random'] = bootstrap(np.asarray(summary['test']['episode_success']) - random_success, protocol)
    payload = {'analysis_kind': 'Supplemental diagnostic, not the frozen primary contrast',
               'definition': 'Exact expected success of uniform choice over the three recorded policy candidates',
               'comparisons': comparisons}
    (root / 'random-choice-comparisons.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
