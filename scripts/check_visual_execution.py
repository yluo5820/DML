"""Reserved-source compatibility check for RGB snapshots in native workers.

No new policy optimization or held-out outcomes: replay recorded engineering
commands, then repeat two engineering prefixes in reversed branch order.
"""
import argparse
import json
from pathlib import Path
import pickle
import time
import numpy as np
from mulligan_runtime import Farm,placement,trace_arrays,atomic_json
from dml_pilot.paper_baselines.visual_world_model import sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--engineering',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);farm=Farm(4);rows=[]
    try:
        for source in (61990,61991):
            directory=a.engineering/'sources'/str(source);data=np.load(directory/'episode.npz',allow_pickle=False);bank=np.load(directory/'bank.npz',allow_pickle=False)
            with (directory/'snapshot.pkl').open('rb') as f:snapshot=pickle.load(f)
            assert snapshot['env']['timestep']==60 and snapshot['source']==source
            farm.call('reset',[(source,placement(source))]*4);farm.call('restore',[(snapshot,)]*4)
            checked=0
            for start in range(60,len(data['commands']),6):
                commands=data['commands'][start:start+6];results=farm.call('commands',[(commands,True)]*4)
                for result in results:
                    assert len(result['trace'])==len(commands)
                    np.testing.assert_array_equal(np.array(result['integration']),data['integration'][start+1:start+1+len(commands)])
                    trace=trace_arrays(result['trace']);np.testing.assert_array_equal(trace['inputs'],data['policy_inputs'][start:start+len(commands)])
                    np.testing.assert_array_equal(trace['actions'],commands);checked+=len(commands)
            saved={}
            for slot in (0,1,1,0):
                farm.call('restore',[(snapshot,)]*4);results=farm.call('commands',[(bank['commands'][0,slot],True)]*4)
                arrays={f'lane{i}_{key}':value for i,r in enumerate(results) for key,value in trace_arrays(r['trace']).items()}
                arrays.update({f'lane{i}_integration':np.array(r['integration']) for i,r in enumerate(results)})
                if slot in saved:
                    for key in arrays:np.testing.assert_array_equal(arrays[key],saved[slot][key])
                else:saved[slot]=arrays
            row={'source':source,'four_worker_recorded_continuation_exact':True,'recorded_steps_compared':checked,'two_prefix_reverse_order_exact':True,
                 'snapshot_sha256':sha256(directory/'snapshot.pkl'),'recorded_episode_sha256':sha256(directory/'episode.npz')}
            rows.append(row);print(json.dumps(row),flush=True)
        atomic_json(a.output/'verification.json',{'passed':True,'engineering_only':True,'new_policy_futures_generated':False,'device':'CPU physics; recorded actions only','created_unix':time.time(),'sources':rows})
    finally:farm.close()
if __name__=='__main__':main()
