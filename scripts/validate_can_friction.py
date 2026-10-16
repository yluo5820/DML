"""Physics-reset identity and unchanged factual trajectory under branching."""
import json
from pathlib import Path
import pickle
import numpy as np
from dml_pilot.diffusion_backend import DiffusionBackend
from dml_pilot.engine import atomic_json, branch, compare_replays

c=json.loads(Path('configs/can_friction_development.json').read_text())
b=DiffusionBackend(c['checkpoint'],c['upstream'],c['env_metadata'],difficulty=c['difficulty'])
b.reset(2000)
f=b._raw.sim.model.geom_friction.copy()
for _ in range(5):
    for a in b.propose():
        b.step(a)
a=b.propose(); snapshot=pickle.loads(pickle.dumps(b.snapshot()))
first=branch(b,a,24)
b.restore(snapshot); second=branch(b,a,24)
replay=compare_replays(first,second,0.)
assert replay['passed']
b.reset(2000)
assert np.array_equal(b._raw.sim.model.geom_friction,f)
b.restore(snapshot); third=branch(b,a,24)
fresh=compare_replays(first,third,0.)
assert fresh['passed']
b.difficulty={'grip_friction_scale':.15}
b.reset(2000)
try:
    b.restore(snapshot)
except ValueError:
    different_rejected=True
else:
    raise AssertionError('Different-physics snapshot accepted')
b.close()
old=Path('runs/friction-dev-008/episode-00000/natural.npz')
new=Path('runs/can-friction-development/episodes/episode-00000/natural.npz')
with np.load(old) as x,np.load(new) as y:
    factual={k:bool(np.array_equal(x[k],y[k])) for k in ['observations','actions','success']}
assert all(factual.values())
report={'replay':replay,'fresh_reset_restore':fresh,'repeated_reset_friction_unchanged':True,
        'different_friction_snapshot_rejected':different_rejected,'branched_factual_equals_uninterrupted':factual}
output=Path('reports/can-friction-baselines-2026-10-16/physics_validation.json')
output.parent.mkdir(parents=True,exist_ok=True)
atomic_json(output,report)
print(json.dumps(report,indent=2))
