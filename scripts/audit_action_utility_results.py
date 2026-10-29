"""Independent paired-outcome audit; never changes models or collection."""
import hashlib,json
from pathlib import Path
import numpy as np
run=Path('runs/presentation-action-utility-2026-10-29')
read=lambda p:json.loads(p.read_text())
p=read(run/'protocol.json');r=read(run/'evaluation/results.json');f=read(run/'frozen.json')
for path,digest in f['sha256'].items():
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
rows=[read(x) for x in (run/'data').glob('shard-*/episodes/episode-*/episode.json')]
assert sorted(x['seed'] for x in rows)==list(range(25000,25256))
raw=np.load(run/'evaluation/raw.npz');y=raw['success'].astype(float);n=len(y)
assert n==256 and np.array_equal(raw['seeds'],np.arange(25000,25256))
byseed={x['seed']:x for x in rows}
for i,seed in enumerate(raw['seeds']):
 row=byseed[int(seed)];records={x['candidate_id']:x for x in row['records']}
 if records:
  assert np.array_equal(y[i],[records[c]['success'] for c in p['candidate_order']])
  assert all(x['nominal_replay']['passed'] and x['nominal_replay']['maximum_error']==0 for x in row['checks'])
rng=np.random.default_rng(p['bootstrap_seed']);draw=rng.integers(n,size=(p['bootstrap_repetitions'],n));nom=y[:,0]
for name,m in r['methods'].items():
 choice=raw[name+'_choice'];v=y[np.arange(n),choice];d=v-nom
 assert abs(v.mean()-m['success_rate'])<1e-12
 assert abs(d.mean()-m['minus_nominal'])<1e-12
 assert np.allclose(np.quantile(d[draw].mean(1),[.025,.975]),m['paired_95pct'],atol=1e-12)
 assert int(((nom==0)&(v==1)).sum())==m['rescues']
 assert int(((nom==1)&(v==0)).sum())==m['lost_successes']
 for control in p['observation_only_controls']:
  if name.startswith(control+'_'):assert (choice==0).all()
out={'passed':True,'episodes':n,'all_method_paired_intervals_reproduced':True,'frozen_hashes_verified':len(f['sha256']),'all_rescues_and_lost_successes_verified':True}
(run/'evaluation/independent_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
