"""Relocate pinned simulator assets without weakening the original model hash."""
import hashlib
import multiprocessing as mp
from pathlib import Path
import re
import traceback
import numpy as np
from mulligan_runtime import SquareState,Farm,ReferencePolicy
from visual_fullbank_common import read,sha


def relocated_xml(xml,current_root,original_root,expected,assets):
    prefix=str(current_root).rstrip('/')+'/'
    seen=set()
    def replace(match):
        path=match.group(1)
        assert path.startswith(prefix),'Unexpected model asset root'
        relative=path[len(prefix):]
        assert relative in assets,'Unpinned simulator asset'
        seen.add(relative)
        return 'file="'+original_root.rstrip('/')+'/'+relative+'"'
    result=re.sub(r'file="([^"]+)"',replace,xml)
    assert seen==set(assets),'Simulator asset inventory changed'
    assert hashlib.sha256(result.encode()).hexdigest()==expected,'Model changed beyond asset relocation'
    return result


class PortableSquare(SquareState):
    def __init__(self,portability):
        super().__init__()
        import robosuite
        self.asset_root=Path(robosuite.__file__).parent/'models/assets'
        self.portability=portability
        for name,h in portability['assets'].items():assert sha(self.asset_root/name)==h,name
        self.identity=None

    def restore(self,s):
        xml=self.raw.sim.model.get_xml()
        current=hashlib.sha256(xml.encode()).hexdigest()
        relocated_xml(xml,self.asset_root,self.portability['original_asset_root'],s['model_hash'],self.portability['assets'])
        self.identity={'source':self.source,'current_xml_sha256':current,'original_xml_sha256':s['model_hash'],
                       'current_asset_root':str(self.asset_root),'asset_count':len(self.portability['assets']),
                       'exact_relocated_xml_match':True}
        # Delegate every original state/controller/RNG assertion without modification.
        self.model_hash=s['model_hash']
        return super().restore(s)

    def model_identity(self):return self.identity


def portable_worker(pipe,portability):
    env=None
    try:
        env=PortableSquare(portability);pipe.send(('ok',True))
        while True:
            command,args=pipe.recv()
            if command=='close':break
            pipe.send(('ok',getattr(env,command)(*args)))
    except BaseException:pipe.send(('error',traceback.format_exc()))
    finally:
        if env is not None:env.close()
        pipe.close()


class PortableFarm(Farm):
    def __init__(self,lanes,portability):
        self.pipes=[];self.processes=[];ctx=mp.get_context('spawn')
        for _ in range(lanes):
            a,b=ctx.Pipe();p=ctx.Process(target=portable_worker,args=(b,portability));p.start();b.close()
            self.pipes.append(a);self.processes.append(p)
        try:
            for p in self.pipes:self.receive(p)
        except BaseException:self.close();raise


class ParentCompatiblePolicy(ReferencePolicy):
    """Keep the old four-future CUDA inference shape; batch twelve new lanes."""
    def bank(self,observations,seeds,n=32,noise=None):
        if len(observations)!=16:return super().bank(observations,seeds,n=n,noise=noise)
        parts=[super(ParentCompatiblePolicy,self).bank(observations[a:b],seeds[a:b],n=n,
                noise=None if noise is None else noise[a*n:b*n]) for a,b in ((0,4),(4,16))]
        return {k:sum([p[k] for p in parts],[]) if isinstance(parts[0][k],list)
                else np.concatenate([p[k] for p in parts],axis=0) for k in parts[0]}

    def check_native_batch(self,observations,n=32):
        if len(observations)!=16:return super().check_native_batch(observations,n=n)
        checks=[super(ParentCompatiblePolicy,self).check_native_batch(observations[a:b],n=n) for a,b in ((0,4),(4,16))]
        return {k:max(c[k] for c in checks) for k in checks[0]}
