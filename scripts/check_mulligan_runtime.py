"""Pinned-reference engineering checks; never uses scientific pilot source IDs."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    import torch
    torch.set_num_threads(1)
    manifest=json.loads((args.inputs/'manifest.json').read_text())
    for row in manifest['files']:
        f=args.inputs/row['path'];assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
    from mulligan.utils.load_pretrained import load_policy_from_checkpoint
    # Only load checkpoints after matching their pinned public release hashes.
    parent=torch.load(args.inputs/'idql/seed-1/policy.pt',map_location='cpu',weights_only=False)
    child=torch.load(args.inputs/'divl/seed-1/policy.pt',map_location='cpu',weights_only=False)
    assert set(parent['actor_state_dict'])==set(child['actor_state_dict'])
    for name,tensor in parent['actor_state_dict'].items():assert torch.equal(tensor,child['actor_state_dict'][name]),name
    assert (args.inputs/'idql/seed-1/stats.json').read_bytes()==(args.inputs/'divl/seed-1/stats.json').read_bytes()
    policy,normalizer,_=load_policy_from_checkpoint(args.inputs/'divl/seed-1',device='cpu')
    assert policy.chunk_size==6 and policy.actor.config.horizon==8 and policy.action_dim==7
    assert policy.config.num_q_networks==2 and policy.config.gamma==.99
    assert policy.actor.config.noise_scheduler_type=='DDIM'
    from mulligan.sim.envs import create_robosuite_env,unwrap_env
    env=create_robosuite_env('square_narrow',seed=30990,use_render_wrapper=False)
    obs=env.reset();raw=unwrap_env(env)
    inventory={}
    for i,r in enumerate(raw.robots):
        inventory[f'robot{i}']={k:type(v).__name__ for k,v in vars(r).items()}
        inventory[f'composite{i}']={k:type(v).__name__ for k,v in vars(r.composite_controller).items()}
        for k,c in r.part_controllers.items():inventory[f'part{i}-{k}']={a:type(b).__name__ for a,b in vars(c).items()}
    report={'passed':True,'elapsed_seconds':time.monotonic()-start,'actor_tensor_identity':True,
            'actor_tensor_count':len(parent['actor_state_dict']),'normalization_identity':True,
            'versions':{p:importlib.metadata.version(p) for p in ['torch','numpy','mujoco','robosuite','lerobot']},
            'policy':{'state_dim':policy.state_dim,'action_dim':policy.action_dim,'execution_horizon':policy.chunk_size,'prediction_horizon':policy.actor.config.horizon},
            'observation_shapes':{k:list(v.shape) for k,v in obs.items()},'controller_inventory':inventory,
            'env_inventory':{k:type(v).__name__ for k,v in vars(raw).items()},'source':30990,'scientific_data':False}
    (args.output/'runtime-contract.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if 'inventory' not in k},indent=2),flush=True)
    env.close()


if __name__=='__main__':main()
