"""Independent offline recount of pinned Mulligan simulation records.

Does not import or call the reference verifier's numerical routines.
"""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/mulligan-reference-2026-11-01'
REPORT=ROOT/'reports/reference-mechanism-check-2026-11-01'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    source=RUN/'source';revisions=read(source/'release/revisions.json')['repos']
    official=read(RUN/'official-verification.json')
    assert all(v.get('FAIL',0)==0 and v.get('skipped',0)==0 for v in official['summary'].values())
    published={(p['task'],p['round'],p['method']):p for p in read(source/'release/paper-results.json')['points']}
    models={c['checkpoint']:c for m in read(source/'release/models.json')['models'] for c in m['checkpoints']}
    inputs={};groups=defaultdict(list);records={};rows_by_key={}
    for task in ['square_narrow','square_broad']:
        repo='mulligan/sim-'+task.replace('_','-')+'-r00-r03-eval'
        base=RUN/'hub-cache'/('datasets--'+repo.replace('/','--'))/'snapshots'/revisions[repo]['revision']
        index=read(base/'meta/mainline-evaluations.json')
        inputs[str(base/'meta/mainline-evaluations.json')]=sha(base/'meta/mainline-evaluations.json')
        assert len(index)==160
        for row in index:
            path=base/row['data'];inputs[str(path)]=sha(path)
            assert inputs[str(path)]==row['dataSha256']
            f=pd.read_parquet(path).sort_values('point_idx')
            assert f['point_idx'].nunique()==len(f) and len(f)==row['episodes']
            assert np.isin(f['success'],[0,1]).all()
            k=int(f['success'].sum());n=len(f)
            assert k==row['successes'] and int(f['length'].sum())==row['totalSteps']
            group=(task,f"R{row['round']}",row['arm']);key=group+(int(row['seed']),)
            assert key not in records
            groups[group].append((int(row['seed']),k,n))
            columns=['point_idx','nut_x','nut_y','nut_yaw']+(['peg_x','peg_y'] if task=='square_broad' else [])
            coord=hashlib.sha256(f[columns].to_numpy(dtype=np.float64).tobytes()).hexdigest()
            records[key]=(f['success'].to_numpy(dtype=np.int8),coord)
            rows_by_key[key]=row
    verification=[]
    for key,values in sorted(groups.items()):
        assert [r[0] for r in sorted(values)]==[1,2,3,4,5]
        counts=[[k,n] for _,k,n in sorted(values)]
        assert counts==official['points']['sim'][' '.join(key)]
        # Reproduce the release's explicitly documented four-decimal percent convention.
        rates=np.array([round(100*k/n,4)/100 for k,n in counts])
        mean=float(rates.mean());half=float(t.ppf(.975,4)*rates.std(ddof=1)/np.sqrt(5))
        p=published[key]
        np.testing.assert_allclose([mean,mean-half,mean+half],[p['rate'],p['lower'],p['upper']],rtol=0,atol=1e-12)
        verification.append({'task':key[0],'round':key[1],'method':key[2],'counts':counts,'mean':mean,'interval_95':[mean-half,mean+half]})
    contrasts=[]
    for task in ['square_narrow','square_broad']:
        for round_idx in range(4):
            for arm in ['human_baseline','mulligan']:
                seeds=[]
                for seed in range(1,6):
                    k1=(task,f'R{round_idx}',arm+'_n1',seed);k32=(task,f'R{round_idx}',arm+'_n32',seed)
                    y1,c1=records[k1];y32,c32=records[k32];r1=rows_by_key[k1];r32=rows_by_key[k32]
                    assert c1==c32 and r1['gridManifestHash']==r32['gridManifestHash']
                    assert r1['numActionSamples']==1 and r32['numActionSamples']==32
                    model=models[r32['artifact'].removeprefix('hf://')]
                    parent=model.get('parent_checkpoint')
                    assert parent is not None
                    assert parent['repo']+'/'+parent['subfolder']==r1['artifact'].removeprefix('hf://')
                    seeds.append({'seed':seed,'episodes':len(y1),'n1_success':float(y1.mean()),'n32_success':float(y32.mean()),
                                  'difference':float((y32-y1).mean()),
                                  'n1_failure_n32_success':int(((y1==0)&(y32==1)).sum()),
                                  'n1_success_n32_failure':int(((y1==1)&(y32==0)).sum()),
                                  'shared_state_hash':c1,'parent_provenance_verified':True})
                d=np.array([s['difference'] for s in seeds]);half=float(t.ppf(.975,4)*d.std(ddof=1)/np.sqrt(5))
                contrasts.append({'task':task,'round':round_idx,'arm':arm,
                                  'n1_success':float(np.mean([s['n1_success'] for s in seeds])),
                                  'n32_success':float(np.mean([s['n32_success'] for s in seeds])),
                                  'difference':float(d.mean()),'interval_95':[float(d.mean()-half),float(d.mean()+half)],'seeds':seeds})
    result={'passed':True,'source_revision':'bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8',
            'official_report_sha256':sha(RUN/'official-verification.json'),
            'independently_recounted_points':len(verification),'seed_records':len(records),
            'unique_parquet_files':sum(p.endswith('.parquet') for p in inputs),
            'published_point_checks':verification,'reranking_contrasts':contrasts,
            'input_sha256':inputs,'script_sha256':sha(__file__),
            'interpretation':'Recount of released records, not new policy execution. Contrast intervals are paired Student-t over five training seeds on fixed grids. Parent lineage verified from release metadata, not tensor equality. Per-state outcome switches are not matched-randomness one-chunk rescue estimates.'}
    (REPORT/'mulligan-independent-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Verified',len(verification),'points from',len(records),'seed records.')
    for c in contrasts:
        print(c['task'],c['round'],c['arm'],round(100*c['n1_success'],3),round(100*c['n32_success'],3),round(100*c['difference'],3),[round(100*v,3) for v in c['interval_95']])


if __name__=='__main__':main()
