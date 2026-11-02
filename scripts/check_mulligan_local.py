"""Excluded engineering: live state restoration and independent critic numerics."""
from pathlib import Path
import argparse,json,pickle,time
import numpy as np
from mulligan_runtime import SquareState,ReferencePolicy,flatten,trace_arrays
from audit_mulligan_pilot import load_weights,numpy_q,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists();a.output.mkdir(parents=True);start=time.time()
    env=SquareState()
    try:
        obs=env.reset(30990);env.commands(np.zeros((12,7),np.float32));snapshot=env.snapshot()
        commands=np.zeros((6,7),np.float32);commands[:,0]=.025;commands[:,6]=-1
        live=env.commands(commands,True);env.restore(snapshot);replayed=env.commands(commands,True)
        for key in ['obs','integration']:np.testing.assert_array_equal(live[key],replayed[key])
        for key,value in trace_arrays(live['trace']).items():np.testing.assert_array_equal(value,trace_arrays(replayed['trace'])[key])
        assert live['final_state_sha256']==replayed['final_state_sha256']
        np.savez_compressed(a.output/'live-restored.npz',live=np.asarray(live['integration']),restored=np.asarray(replayed['integration']))
        policy=ReferencePolicy(a.inputs/'divl/seed-1')
        batch=policy.check_native_batch([obs,live['obs']],n=2)
        manifest,stats,weights=load_weights(a.inputs)
        with (a.previous/'snapshot-30990.pkl').open('rb') as f:s=pickle.load(f)
        with np.load(a.previous/'bank-30990.npz') as f:bank={k:f[k] for k in f.files}
        q=numpy_q(flatten(s['obs']),bank['normalized'][0],stats,weights)
        error=float(np.max(np.abs(q-bank['q_members'][0])));np.testing.assert_allclose(q,bank['q_members'][0],atol=5e-5,rtol=2e-5)
        result={'passed':True,'source':30990,'scientific_collection_started':False,'elapsed_seconds':time.time()-start,'exact_live_restore':True,'native_batch2_samples2':batch,'numpy_critic_max_absolute_error':error,'numpy_critic_tolerance':{'atol':5e-5,'rtol':2e-5},'model_manifest_sha256':sha(a.inputs/'manifest.json'),'code_sha256':{str(f):sha(f) for f in [Path(__file__),Path(__file__).with_name('mulligan_runtime.py'),Path(__file__).with_name('audit_mulligan_pilot.py')]},'scope':'Short engineering state restore and batch-order test; the separate full-horizon CUDA/16-lane checks remain mandatory.'}
        (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    finally:env.close()


if __name__=='__main__':main()
