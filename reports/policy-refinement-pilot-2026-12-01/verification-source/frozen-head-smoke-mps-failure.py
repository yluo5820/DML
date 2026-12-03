# Preserved diagnostic command from the failed stage-marker probe.
# Do not run as validation: intentionally retains the omitted map_location.
from audit_policy_refinement_pilot import IndependentHeads,load
from pathlib import Path
import numpy as np,torch
print('beforeheadload',flush=True)
h=IndependentHeads('runs/visual-baselines-fresh-2026-11-21-inputs');print('loaded',flush=True)
p=load('runs/visual-baselines-fresh-2026-11-21-cluster/engineering/data/sources/65043/prefix.npz');print('prefix',flush=True)
f=load('runs/visual-baselines-fresh-2026-11-21-cluster/engineering/fit/features/65043.npz');print('features',flush=True)
z=load('runs/visual-baselines-fresh-2026-11-21-inputs/encoded/65043.npz');print('encoded',flush=True)
b=load('runs/visual-baselines-fresh-2026-11-21-cluster/engineering/data/sources/65043/bank.npz');print('bank',b['commands'].shape,flush=True)
nominal=int(b['choices'][0]);a=np.repeat(b['commands'][:,nominal],18,axis=0);print('repeat',flush=True)
from dml_pilot.paper_baselines.foresight import CausalFailureTransformer
print('beforemodel',flush=True);fo=CausalFailureTransformer(activation='gelu').eval();print('constructed',flush=True)
fo.load_state_dict(torch.load(Path('runs/visual-baselines-fresh-2026-11-21-inputs/fit/heads/foresight.pt'),weights_only=True)['model']);print('state',flush=True)
