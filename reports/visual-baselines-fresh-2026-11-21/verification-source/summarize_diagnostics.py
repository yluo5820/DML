"""Descriptive score-margin and selected-outcome diagnostics; no new trials."""
import hashlib
import json
from pathlib import Path
import numpy as np

base=Path('runs/visual-baselines-fresh-2026-11-21-local-audit')
assert json.loads((base/'verification.json').read_text())['passed']
raw=json.loads((base/'raw_predictions.json').read_text())['sources']
results=json.loads((base/'results.json').read_text())
assert [r['source'] for r in raw]==list(range(67000,67128))
arms=list(results['arms'])
values={a:np.asarray([r['success'][a] for r in raw],dtype=np.int64) for a in arms}
for arm,arr in values.items():
    assert arr.shape==(128,4)
    assert float(arr.mean())==results['arms'][arm]['success_rate']
methods={}
for name in ('foresight','fierce_inspired'):
    scores=np.asarray([r['raw_failure_logits'][name] for r in raw])
    sorted_scores=np.sort(scores,axis=1);gaps=sorted_scores[:,1]-sorted_scores[:,0]
    methods[name]={'smallest_two_score_gap_min_median_max':[float(gaps.min()),float(np.median(gaps)),float(gaps.max())],
                   'exact_minimum_ties_sources':int(((scores==scores.min(1,keepdims=True)).sum(1)>1).sum()),
                   'candidate_score_range_median':float(np.median(np.ptp(scores,axis=1)))}
stack=np.stack(list(values.values()))
different=(stack.max(0)!=stack.min(0))
out={'sampling_unit':'128 starting sources; four paired futures per source',
     'all_sources_eligible':all(r['eligible'] for r in raw),
     'all_five_arms_identical_paired_outcome_vectors_sources':int((~different.any(1)).sum()),
     'sources_with_any_selected_arm_outcome_difference':int(different.any(1).sum()),
     'nested_futures_with_any_selected_arm_outcome_difference':int(different.sum()),
     'success_counts':{a:int(v.sum()) for a,v in values.items()},
     'score_margin_diagnostics':methods,
     'limitation':'Only selected candidates were executed; these diagnostics do not estimate full proposal-bank headroom.',
     'raw_predictions_sha256':hashlib.sha256((base/'raw_predictions.json').read_bytes()).hexdigest()}
assert not (base/'secondary-diagnostics.json').exists()
(base/'secondary-diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
