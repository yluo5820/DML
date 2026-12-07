from pathlib import Path
import argparse,json,hashlib
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
d=json.loads(a.audit.read_text());assert d['passed'] and d['scientific_verification_complete']
assert not a.output.exists()
checks=0
for role,ids in [('dev',list(range(69000,69008))),('fresh',list(range(69100,69132)))]:
 result=d['statistics'][role];n=len(ids);f=4 if role=='dev' else 8
 raw=[]
 for sid in ids:
  folder=a.run/role/str(sid);complete=json.loads((folder/'complete.json').read_text())
  with np.load(folder/'outcomes.npz') as z:y=z['success'].copy()
  with np.load(folder/'scores.npz') as z:scores={k:z['scores_'+k].copy() for k in ['native','foresight','fierce']}
  raw.append((y,scores,complete['early_success']))
 assert result['source_ids']==ids and result['allocated_sources']==n and result['futures_per_candidate']==f
 assert result['early_successes']==sum(r[2] for r in raw)
 resamples=np.random.default_rng(2026120101).integers(n,size=(10000,n))
 for bank,slots in [('union',list(range(18))),('endpoint',[0,1,*range(2,10)]),('path_bend',[0,1,*range(10,18)])]:
  k=len(slots);values={name:[] for name in result['banks'][bank]['methods']};binary={name:[] for name in values if name!='uniform_expected'};chosen={name:[] for name in values if name not in ['uniform_expected','opposite_half_selector']}
  counts=[]
  for y,sc,early in raw:
   bank_y=y[slots].astype(int);count=bank_y.sum(1);counts.append(count.tolist())
   select={'nominal':0,'neutral_replan':1,'native':int(np.argmax(sc['native'][slots])),'foresight':int(np.argmin(sc['foresight'][slots])),'fierce':int(np.argmin(sc['fierce'][slots])),'same_bank_hindsight':int(np.argmax(count))}
   if early:select={name:0 for name in select}
   for name,index in select.items():
    chosen[name].append(slots[index]);binary[name].append(bank_y[index]);values[name].append(int(count[index])*k)
   half=f//2;left=int(np.argmax(bank_y[:,:half].sum(1)));right=int(np.argmax(bank_y[:,half:].sum(1)))
   if early:left=right=0
   cross=np.r_[bank_y[right,:half],bank_y[left,half:]];binary['opposite_half_selector'].append(cross);values['opposite_half_selector'].append(int(cross.sum())*k);values['uniform_expected'].append(int(count.sum()))
  assert counts==result['banks'][bank]['candidate_success_counts']
  def verify_stat(num,r):
   global checks
   x=np.array(num,dtype=float)/(k*f)
   assert np.allclose(x,r['source_values'],atol=1e-14,rtol=0)
   assert abs(x.mean()-r['mean'])<1e-14
   assert np.allclose(np.percentile(x[resamples].mean(1),[2.5,97.5]),r['interval_95'],atol=1e-14,rtol=0)
   checks+=1
  for name,num in values.items():
   m=result['banks'][bank]['methods'][name];verify_stat(num,m['success'])
   if name in chosen:assert chosen[name]==m['logical_choices']
   for base in ['nominal','uniform_expected']:
    delta=np.array(num)-np.array(values[base]);r=m['versus_nominal' if base=='nominal' else 'versus_uniform'];verify_stat(delta,r)
    assert [int((delta>0).sum()),int((delta<0).sum()),int((delta==0).sum())]==[r['sources_improved'],r['sources_worsened'],r['sources_tied']]
    if name in binary and base=='nominal':
     av=np.array(binary[name]);bv=np.array(binary['nominal']);assert int(((av==1)&(bv==0)).sum())==r['rescues'];assert int(((av==0)&(bv==1)).sum())==r['lost_successes']
   checks+=1
  if bank=='union':
   assert result['primary']['source_values']==result['banks']['union']['methods']['foresight']['versus_uniform']['source_values']
   av=np.array(binary['foresight'])
   for name in ['nominal','native','fierce']:
    bv=np.array(binary[name]);r=result['secondary_paired_selectors']['foresight_minus_'+name];verify_stat((av-bv).sum(1)*k,r)
    assert int(((av==1)&(bv==0)).sum())==r['rescues'];assert int(((av==0)&(bv==1)).sum())==r['lost_successes']
report={'passed':True,'checks':checks,'audit_sha256':hashlib.sha256(a.audit.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Both complete cohorts, all three banks, all selectors, exact choices, denominators, gains, source-bootstrap intervals, rescues/losses and improved/worsened/tied counts independently recomputed from raw records. No new simulation.','floating_statistic_comparison_atol':1e-14}
a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
