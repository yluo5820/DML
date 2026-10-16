"""Score completed development banks with verified diffusion loss; cache by state."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from dml_pilot.baseline_scores import diffusion_loss_samples
from dml_pilot.diffusion_backend import load_policy
from dml_pilot.engine import atomic_json, load_records
from dml_pilot.metrics import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='runs/can-diffusion-pilot')
    parser.add_argument('--output', default='reports/diffusion-pilot-2026-10-16/diffusion_loss_pilot.json')
    args = parser.parse_args()
    run = Path(args.run)
    manifest = json.loads((run/'manifest.json').read_text())
    config = manifest['config']
    torch.set_num_threads(1)
    policy, _ = load_policy(config['checkpoint'], config['upstream'])
    rows, _ = load_records(run)
    grouped = {}
    for row in rows:
        grouped.setdefault(row['state_id'], []).append(row)
    cache = run/'scores/diffusion_loss'
    cache.mkdir(parents=True, exist_ok=True)
    scorer_hash = hashlib.sha256(Path('src/dml_pilot/baseline_scores.py').read_bytes()).hexdigest()
    times, scored = [], []
    for sid, bank in grouped.items():
        source = json.loads((run/'episodes'/bank[0]['source_episode_id']/sid/'source.json').read_text())
        actions = np.asarray([r['full_prediction'] for r in bank])
        inputs_hash = hashlib.sha256(json.dumps({'source': source, 'actions': actions.tolist()}, sort_keys=True).encode()).hexdigest()
        identity = {'collection_fingerprint': manifest['fingerprint'], 'scorer_sha256': scorer_hash,
                    'inputs_sha256': inputs_hash, 'samples': 100, 'seed_rule': 'sha256(state_id) first 8 hex'}
        path = cache/(sid+'.json')
        if path.exists():
            cached = json.loads(path.read_text())
            if cached['identity'] != identity:
                raise RuntimeError('Score cache input, code, or configuration changed')
        else:
            seed = int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)
            generator = torch.Generator().manual_seed(seed)
            noise = torch.randn((100, 10, 10), generator=generator)
            start = time.perf_counter()
            losses = diffusion_loss_samples(policy, source['observation_history'], actions, noise, torch.arange(100))
            cached = {'identity': identity, 'seconds': time.perf_counter()-start,
                      'risk': dict(zip((r['candidate_id'] for r in bank), losses.mean(axis=1).tolist()))}
            atomic_json(path, cached)
        times.append(cached['seconds'])
        for row in bank:
            scored.append({**row, 'scores': {**row['scores'], 'negative_diffusion_loss': -cached['risk'][row['candidate_id']]}})
    summary = summarize(scored, bootstrap_repetitions=1000, seed=2026)
    summary.update(evidence_kind='development_pilot_only', source_run=str(run),
                   collection_complete=len(grouped) >= config['target_states'],
                   raw_score='negative expected diffusion loss; larger = preferred action',
                   score_seconds=float(sum(times)), samples_per_candidate=100,
                   limitations=['No calibrated alarms or natural-rollout AUROC comparison yet.',
                                'Same-state raw scores tested on development branches only; not an independent research test.',
                                'Score uses full 10-slot prediction; controlled alternatives preserve the two unexecuted slots.',
                                'Policy-sampled alternatives may also differ in the two unexecuted slots.'])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
