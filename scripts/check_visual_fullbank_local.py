"""Pre-submission artifact staging and excluded-source local execution checks."""
import argparse
from pathlib import Path
import time
import numpy as np
from visual_fullbank_common import read,write,stage_inputs,save_candidate,sha
from visual_fullbank_statistics import summarize
from run_visual_fullbank import load_source


def main():
    p=argparse.ArgumentParser()
    for name in ('config','parent','bundle','old_pilot','output'):p.add_argument('--'+name.replace('_','-'),type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);cfg=read(a.config);started=time.time()
    stage_inputs(cfg,a.parent,a.bundle,a.output)
    old=read(a.old_pilot/'evaluation/raw_predictions.json');old_result=read(a.old_pilot/'evaluation/results.json')
    adapted=dict(cfg,source_ids=[r['source'] for r in old],bootstrap_seed=old_result['bootstrap_seed'],bootstrap_draws=old_result['bootstrap_draws'])
    locks=[]
    for row in old:
        choices={name:int(np.argmax(row['scores'])) for name in cfg['arms']}
        locks.append({'eligible':True,'choices':choices,'native_min_q':row['scores'],
                      'logits':{'foresight':(-np.asarray(row['scores'])).tolist(),'fierce_inspired':(-np.asarray(row['scores'])).tolist()}})
    result=summarize(np.asarray([r['outcomes'] for r in old]),locks,adapted)
    assert result['primary']==old_result['primary'],'Original full-bank primary must reproduce exactly'
    from mulligan_runtime import ReferencePolicy,placement
    from visual_fullbank_runtime import PortableFarm
    from preflight_mulligan import rollout,compare
    policy=ReferencePolicy(a.bundle/'inputs/divl/seed-1','cpu');farm=PortableFarm(4,cfg['model_portability'])
    try:
        source=cfg['engineering_sources'][0];lock,snapshot,commands=load_source(a.output,source)
        farm.call('reset',[(source,placement(source))]*4)
        obs=farm.call('restore',[(snapshot,)]*4);native=policy.check_native_batch(obs)
        runs={};checks=[]
        for order,slot in enumerate([0,1,1,0]):
            r=rollout(policy,farm,snapshot,commands[slot],[100,101,102,103],72,True)
            if slot in runs:checks.append(compare(runs[slot],r))
            else:runs[slot]=r
            save_candidate(a.output/f'local-engineering-order{order}.npz',r,{'source':source,'slot':slot,'excluded_engineering':True})
        receipt={'passed':True,'created_unix':time.time(),'elapsed_seconds':time.time()-started,
                 'frozen_bundle_and_128_source_staging_passed':True,'original_32_source_primary_exactly_reproduced':True,
                 'model_identities':farm.call('model_identity',[[]]*4),'cpu_engineering_source':source,'end_step':72,'native_parity':native,'exact_order_checks':checks,
                 'scientific_continuations_collected':0,'cuda_full_horizon_bridge_and_budget_gate':'Required on allocated node before collection',
                 'protocol_sha256':sha(a.config)}
        write(a.output/'verification.json',receipt);print(receipt)
    finally:farm.close()


if __name__=='__main__':main()
