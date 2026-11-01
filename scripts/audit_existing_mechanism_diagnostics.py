"""Independent scalar checks of the exploratory frozen-data diagnostic.

No imports from the diagnostic's numerical implementation. Extra paired ranking
contrast is exploratory; it changes neither original primary comparison.
"""
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/reference-mechanism-check-2026-11-01'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())


def interval(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    gen=np.random.default_rng(2026110109)
    values=[]
    for _ in range(20):
        picks=gen.integers(len(x),size=(500,len(x)))
        values.extend(x[picks].sum(axis=1)/len(x))
    return {'mean':float(x.sum()/len(x)), 'interval_95':np.percentile(values,[2.5,97.5]).tolist(),'sources':len(x)}


def main():
    d=read(REPORT/'diagnostics.json')
    assert sha(ROOT/'scripts/diagnose_existing_mechanisms.py')==d['script_sha256']
    for path,h in d['input_sha256'].items():assert sha(ROOT/path)==h
    raw=read(ROOT/'runs/geometry-fresh-2026-11-01-cluster/evaluation/raw_predictions.json')
    rows=sorted(raw['sources'],key=lambda r:r['seed'])
    assert [r['seed'] for r in rows]==list(range(29000,29128))
    ys=np.asarray([r['outcomes'] for r in rows],dtype=float)
    q=ys.sum(axis=2)/8
    checks={};all_con={};per_success={}
    for arm in ['absolute','object_centered']:
        s=np.asarray([r['scores'][arm]['member_success_logits'] for r in rows]).sum(1)/3
        expanded=np.repeat(s.ravel(),8);y=ys.ravel()
        pos=expanded[y==1];neg=expanded[y==0]
        pair_auc=sum(np.sum(v>neg)+.5*np.sum(v==neg) for v in pos)/(len(pos)*len(neg))
        np.testing.assert_allclose(pair_auc,d['geometry']['models'][arm]['branch_outcome_auc_descriptive'],atol=1e-14)
        conc=[];mse=[];success=[]
        for i in range(128):
            correct=[]
            for a,b in itertools.combinations(range(5),2):
                if q[i,a]!=q[i,b]:
                    correct.append(.5 if s[i,a]==s[i,b] else float((s[i,a]>s[i,b])==(q[i,a]>q[i,b])))
            conc.append(sum(correct)/len(correct) if correct else np.nan)
            p=[1/(1+np.exp(-v)) for v in s[i]]
            mse.append(sum(((p[j]-p[0])-(q[i,j]-q[i,0]))**2 for j in range(1,5))/4)
            success.append(q[i,int(np.argmax(s[i]))])
        all_con[arm]=np.asarray(conc);per_success[arm]=np.asarray(success)
        for key,values in [('concordance',conc),('effect_mse',mse)]:
            calc=interval(values);saved=d['geometry']['models'][arm][key]
            np.testing.assert_allclose([calc['mean']]+calc['interval_95'],[saved['mean']]+saved['interval_95'],atol=1e-12)
        # Independent two-way sums-of-squares identity, using column/row totals.
        total=float(np.sum(s*s)-s.sum()**2/s.size)
        row=float(np.sum(s.sum(1)**2)/5-s.sum()**2/s.size)
        col=float(np.sum(s.sum(0)**2)/128-s.sum()**2/s.size)
        fractions=[row/total,col/total,(total-row-col)/total]
        np.testing.assert_allclose(fractions,list(d['geometry']['models'][arm]['score_variation_fractions'].values()),atol=1e-12)
        checks[arm]={'brute_pair_auc':float(pair_auc),'concordance':interval(conc),'effect_mse':interval(mse),'success':float(np.mean(success))}
    # Partition with bitmasks rather than the original combinations implementation.
    gains=[]
    for mask in range(256):
        first=[j for j in range(8) if mask&(1<<j)]
        if len(first)!=4:continue
        other=[j for j in range(8) if j not in first]
        per=[]
        for i in range(128):
            chosen=int(np.argmax([sum(ys[i,a,j] for j in first) for a in range(5)]))
            per.append(sum(ys[i,chosen,j]-ys[i,0,j] for j in other)/4)
        gains.append(per)
    per_split=np.asarray(gains).sum(0)/70
    np.testing.assert_allclose(per_split,d['geometry']['split_future']['per_source_opposite_half_gain'],atol=1e-14)
    c=read(ROOT/'reports/continuous-geometry-2026-11-01/raw_predictions.json')
    c=sorted(c,key=lambda r:r['seed'])
    assert [r['seed'] for r in c]==list(range(30000,30064))
    continuous={}
    for a,b in [('cem37','grid5'),('uniform37','grid5'),('cem37','uniform37')]:
        delta=np.asarray([sum(x-y for x,y in zip(r['outcomes'][a],r['outcomes'][b]))/8 for r in c])
        calc=interval(delta)
        saved=d['continuous']['cem_minus_uniform'] if b=='uniform37' else d['continuous']['models'][a]['versus_grid5']
        np.testing.assert_allclose([calc['mean']]+calc['interval_95'],[saved['mean']]+saved['interval_95'],atol=1e-14)
        continuous[a+'-minus-'+b]=calc
    for arm,curve in d['trajectories']['curves'].items():
        best=min(curve,key=lambda r:(r['selection']['effect_mse'],r['update']))
        assert best['update']==d['trajectories']['selected_updates_unchanged'][arm]
    result={'passed':True,'original_input_hashes_checked':len(d['input_sha256']),
            'diagnostics_sha256':sha(REPORT/'diagnostics.json'),'script_sha256':sha(__file__),
            'geometry_checks':checks,'continuous_checks':continuous,
            'paired_concordance_geometry_minus_absolute_exploratory':interval(all_con['object_centered']-all_con['absolute']),
            'cross_half_selector_minus_geometry_exploratory':interval(per_split-(per_success['object_centered']-q[:,0])),
            'notes':'Extra contrasts are descriptive, after initial diagnostics. Cross-half selector uses privileged outcomes and is not a deployable method or an upper bound. Bootstrap unit is source.'}
    (REPORT/'diagnostics-independent-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
