from pathlib import Path
import json,hashlib,itertools
import numpy as np
root=Path('runs/policy-refinement-2026-12-06-verified-audit-7601711')
a=json.loads((root/'independent-audit.json').read_text());rows=json.loads((root/'evaluation/raw_predictions.json').read_text())['rows'];checked=0
for role in ['dev','fresh']:
 cohort=[r for r in rows if r['role']==role]
 for bi,bank in enumerate(['union','endpoint','path_bend']):
  b=a['statistics'][role]['banks'][bank];slots=b['logical_slots'];pairs=list(itertools.combinations(range(len(slots)),2))
  for di,name in enumerate(['native','foresight','fierce','half_a_orders_half_b','half_b_orders_half_a']):
   expected=[];unequal=ties=scoreties=0
   for r in cohort:
    if r['early_success']:continue
    y=np.asarray(r['outcomes'],int)[slots];half=y.shape[1]//2
    if name=='half_a_orders_half_b':score=y[:,:half].sum(1);counts=y[:,half:].sum(1)
    elif name=='half_b_orders_half_a':score=y[:,half:].sum(1);counts=y[:,:half].sum(1)
    else:score=np.asarray(r['scores']['scores_'+name])[slots]*(1 if name=='native' else -1);counts=y.sum(1)
    credits=[]
    for i,j in pairs:
     if counts[i]==counts[j]:ties+=1;continue
     unequal+=1
     if score[i]==score[j]:credits.append(.5);scoreties+=1
     else:credits.append(float((score[i]>score[j])==(counts[i]>counts[j])))
    if credits:expected.append(sum(credits)/len(credits))
   v=b['diagnostics'][name]
   assert (len(expected),unequal,ties,scoreties)==(v['informative_sources'],v['unequal_outcome_pairs'],v['outcome_ties'],v['score_ties_on_unequal_pairs'])
   if expected:
    assert np.allclose(expected,v['summary']['source_values'],atol=1e-14,rtol=0)
    ix=np.random.default_rng(2026120101+100+10*bi+di).integers(0,len(expected),(10000,len(expected)))
    means=np.asarray(expected)[ix].mean(1)
    assert np.allclose(np.percentile(means,[2.5,97.5]),v['summary']['interval_95'],atol=1e-14,rtol=0)
   checked+=1
out={'passed':True,'diagnostics_checked':checked,'scope':'Manual candidate-pair comparisons for learned scores and both split directions, all banks and both cohorts; exact informative-source/tie denominators and independently resampled source intervals.','audit_sha256':hashlib.sha256((root/'independent-audit.json').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(root/'local-concordance-crosscheck.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
p=root/'evaluation/verification.json';d=json.loads(p.read_text());d['local_concordance_crosscheck']=out;p.write_text(json.dumps(d,indent=2)+'\n')
