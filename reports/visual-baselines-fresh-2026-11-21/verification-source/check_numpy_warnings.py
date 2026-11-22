"""Investigate macOS BLAS warnings with explicit float64 contractions.

This never changes the executed float32 choices or the primary audit. Check the
two fixed order sources and every node-reported float64 choice disagreement.
"""
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
import torch
from dml_pilot.paper_baselines import numpy_visual_heads as heads

base = Path('runs/visual-baselines-fresh-2026-11-21-cluster/evaluation')
out = Path('runs/visual-baselines-fresh-2026-11-21-local-audit/numpy-warning-check.json')
assert not out.exists()
verification = json.loads((base/'audit/verification.json').read_text())
sources = {67000,67064}
for rows in verification['numerically_close_choice_sources'].values():
    sources.update(r['source'] for r in rows if r['independent_float64_choice'] != r['executed_float32_choice'])

original = heads.linear
def contraction(x, state, key):
    y = np.einsum('...i,oi->...o', np.asarray(x,dtype=np.float64), np.asarray(state[key+'.weight'],dtype=np.float64), optimize=False)
    if key+'.bias' in state:
        y = y + np.asarray(state[key+'.bias'],dtype=np.float64)
    assert np.isfinite(y).all()
    return y

records = []
warning_messages = set()
for name in ('foresight','fierce_inspired'):
    state = heads.export_state(torch.load(base/'fit/heads'/f'{name}.pt', map_location='cpu', weights_only=True)['model'])
    for s in sorted(sources):
        feature = np.load(base/'fit/features'/f'{s}.npz', allow_pickle=False)
        lock = json.loads((base/'fit/choices'/f'{s}.json').read_text())
        a=[];b=[]
        for slot in range(32):
            x=feature['predicted'][slot:slot+1].astype(np.float64)
            def predict():
                return heads.causal_head(state,x) if name=='foresight' else heads.fierce_risk(state,x,feature['remaining'][None].astype(np.float64))
            heads.linear=original
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always'); first=predict()
                warning_messages.update(str(item.message) for item in w)
            heads.linear=contraction
            with np.errstate(over='raise',invalid='raise',divide='raise',under='ignore'):
                second=predict()
            assert np.isfinite(first).all() and np.isfinite(second).all()
            np.testing.assert_allclose(first,second,atol=1e-10,rtol=1e-10)
            a.append(float(first[0,-1]));b.append(float(second[0,-1]))
        np.testing.assert_allclose(b,lock['logits'][name],atol=5e-5,rtol=2e-5)
        records.append({'source':s,'method':name,'candidate_count':32,
                        'max_blas_vs_explicit_contraction_error':float(np.max(np.abs(np.asarray(a)-b))),
                        'independent_argmin_matches':int(np.argmin(a))==int(np.argmin(b))})
heads.linear=original
assert all(r['independent_argmin_matches'] for r in records)
result={'passed':True,'sources':sorted(sources),'candidate_method_scores_checked':32*len(records),
        'records':records,'observed_blas_warnings':sorted(warning_messages),
        'explicit_contraction_nonfinite_results':0,
        'canonical_head_tolerance_unchanged':{'atol':5e-5,'rtol':2e-5},
        'scope':'Numerical warning diagnostic only; no choices, outcomes, model or protocol changes.',
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='records'}))
