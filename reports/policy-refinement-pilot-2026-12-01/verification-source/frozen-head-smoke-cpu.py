"""Comparison only on previously archived65043 features; no data collection."""
import json,numpy as np,torch
from pathlib import Path
from audit_policy_refinement_pilot import IndependentHeads,array_hash,load,sha
from dml_pilot.paper_baselines.foresight import CausalFailureTransformer
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator
out=Path('reports/policy-refinement-pilot-2026-12-01')
bundle=Path('runs/visual-baselines-fresh-2026-11-21-inputs');old=Path('runs/visual-baselines-fresh-2026-11-21-cluster/engineering')
h=IndependentHeads(bundle);print('asset_load_passed',flush=True)
prefix_path=old/'data/sources/65043/prefix.npz';p=load(prefix_path);f=load(old/'fit/features/65043.npz');z=load(bundle/'encoded/65043.npz')
bank=load(old/'data/sources/65043/bank.npz');nominal=int(bank['choices'][0]);commands=np.repeat(bank['commands'][:,nominal],18,axis=0)
members=np.repeat(bank['q_members'][:,nominal],18,axis=0)
state=(p['policy_inputs'][-1]-np.asarray(h.stats['state_mean'],np.float32))/np.asarray(h.stats['state_std'],np.float32)
scores=dict(scores_native=members.min(1),native_q_members=members,native_normalized_commands=np.repeat(bank['normalized'][:,nominal],18,axis=0),native_normalized_state=state[None])
fo=CausalFailureTransformer(activation='gelu').eval();fo.load_state_dict(torch.load(bundle/'fit/heads/foresight.pt',map_location='cpu',weights_only=True)['model'])
fi=ProgressRiskEvaluator().eval();fi.load_state_dict(torch.load(bundle/'fit/heads/fierce_inspired.pt',map_location='cpu',weights_only=True)['model']);print('cpu_head_load_passed',flush=True)
pred=np.repeat(f['predicted'],18,axis=0);valid=torch.ones((1,26),dtype=torch.bool);records={}
with torch.inference_mode():
 for order in (range(18),reversed(range(18))):
  for slot in order:
   a=fo(torch.from_numpy(pred[slot:slot+1]),valid).numpy();b=fi.predicted_risk(torch.from_numpy(pred[slot:slot+1]),torch.from_numpy(f['remaining'][None]),valid).numpy()
   if slot in records:assert all(np.array_equal(x,y) for x,y in zip(records[slot],(a,b)))
   else:records[slot]=(a.copy(),b.copy())
a=np.concatenate([records[i][0] for i in range(18)]);b=np.concatenate([records[i][1] for i in range(18)])
scores.update(foresight_logits=a,fierce_logits=b,scores_foresight=a[:,-1],scores_fierce=b[:,-1],predicted_features=pred,observed_features=f['observed'],remaining=f['remaining'],predicted_steps=np.arange(41,67),encoded_prefix=z['encoded'],encoded_steps=z['steps'])
r={'frozen_manifest_sha256':sha(bundle/'manifest.json'),'verified_frozen_assets':h.hashes,'scorer_source_sha256':sha('scripts/policy_refinement_scoring.py'),'encoder_sha256':h.encoder_sha256,'prefix_sha256':sha(prefix_path),'training_performed':False,'calibration_fitted':False,'actor_sampling_performed':False,'continuation_outcomes_are_inputs':False,'native_observation_bound_to_prefix':True,'executable_command_bytes_preserved':True,'native_reverse_order_exact':True,'visual_reverse_order_exact':True,'canonical_candidate_batch_size':1,'slots':list(range(18)),'observed_steps':[40,60],'executed_steps':[40,59],'imagined_steps':[61,66],'command_sha256':[array_hash(c) for c in commands],'observation_sha256':array_hash(p['policy_inputs'][-1]),'observed_context_sha256':array_hash(z['encoded']),'executed_context_sha256':array_hash(p['commands'][40:60])}
errors=h.verify(scores,r,p,commands,prefix_path,sha('scripts/policy_refinement_scoring.py'))
report=out/'frozen-head-audit-smoke.json'
with report.open('x') as stream:json.dump(dict(passed=True,scope='NumPy-head numerical verification using cached65043 features, archived nativeQ/normalization, repeated existing nominal; no actor/encoder/predictor/simulator/newdata. Receipt is a constructed fixture, not new scientific inference attestation.',source=65043,slots=18,errors=errors,asset_hashes=h.hashes,feature_sha256=sha(old/'fit/features/65043.npz'),encoded_sha256=sha(bundle/'encoded/65043.npz'),native_bank_sha256=sha(old/'data/sources/65043/bank.npz'),audit_source_sha256=sha('scripts/audit_policy_refinement_pilot.py'),smoke_source=Path(__file__).read_text()),stream,indent=2)
print(json.dumps(errors))
