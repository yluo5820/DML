"""DML branching adapter around pinned Mulligan; no changes to reference source.

Actor preprocessing and min-Q selection follow mulligan.agents.idql. Explicit
noise uses LeRobot's supported generate_actions(noise=...) interface to make
continuation streams independent of branch order and the number of live lanes.
"""
from pathlib import Path
import copy
import hashlib
import json
import multiprocessing as mp
import pickle
import random
import traceback
import numpy as np

ROBOT_KEYS=('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos')


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts,separators=(',',':')).encode()).digest()[:8],'little') % (2**63-1)


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def digest(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def flatten(obs):return np.concatenate([obs[k].ravel() for k in ROBOT_KEYS]+[obs['object-state'].ravel()])


def placement(source):
    # Native reference evaluation ranges. Fresh independent uniform placements.
    r=np.random.default_rng(seed_for('mulligan-pilot-placement-v1',source))
    return {'nut_x':float(r.uniform(-.115,-.110)),'nut_y':float(r.uniform(.110,.225)),
            'nut_yaw':float(r.uniform(-np.pi,np.pi))}


class SquareState:
    def __init__(self):
        import mujoco
        from mulligan.sim.envs import create_robosuite_env,unwrap_env
        self.mj=mujoco;self.env=create_robosuite_env('square_narrow',use_render_wrapper=False)
        self.raw=unwrap_env(self.env);self.spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self.obs=None;self.source=None

    def reset(self,source,point=None):
        from mulligan.sim.envs import seed_env
        from mulligan.sim.placement import place_nut,nut_qpos
        self.source=int(source);s=seed_for('environment',self.source)%(2**32)
        random.seed(s);np.random.seed(s);seed_env(self.raw,s)
        self.obs=self.env.reset();p=point or placement(source)
        self.obs=place_nut(self.env,nut_qpos(p['nut_x'],p['nut_y'],p['nut_yaw']))
        self.model_hash=hashlib.sha256(self.raw.sim.model.get_xml().encode()).hexdigest()
        return flatten(self.obs)

    def integration(self):
        sim=self.raw.sim
        a=np.empty(self.mj.mj_stateSize(sim.model._model,self.spec))
        self.mj.mj_getState(sim.model._model,sim.data._data,a,self.spec)
        return a

    def snapshot(self):
        robots=[]
        for r in self.raw.robots:
            robots.append({'parts':{k:{n:copy.deepcopy(v) for n,v in vars(c).items() if n!='sim'} for k,c in r.part_controllers.items()},
                'composite_applied':copy.deepcopy(r.composite_controller._applied_action_dict),
                'grippers':{k:copy.deepcopy(g.current_action) for k,g in r.gripper.items()},
                'recent':{k:copy.deepcopy(v) for k,v in vars(r).items() if k.startswith('recent_')},
                'torques':copy.deepcopy(r.torques)})
        return {'source':self.source,'model_hash':self.model_hash,'integration':self.integration(),
            'obs':copy.deepcopy(self.obs),'robots':robots,
            'env':{k:copy.deepcopy(getattr(self.raw,k)) for k in ['cur_time','timestep','done','_obs_cache','objects_on_pegs']},
            'observables':{k:{n:copy.deepcopy(v) for n,v in vars(o).items() if not callable(v)} for k,o in self.raw._observables.items()},
            'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'env_rng':copy.deepcopy(self.raw.rng.bit_generator.state),
            'peg_rng':self.raw.mulligan_peg_rng.get_state()}

    def restore(self,s):
        assert s['source']==self.source and s['model_hash']==self.model_hash
        sim=self.raw.sim
        self.mj.mj_setState(sim.model._model,sim.data._data,s['integration'],self.spec)
        self.mj.mj_forward(sim.model._model,sim.data._data)
        self.mj.mj_setState(sim.model._model,sim.data._data,s['integration'],self.spec)
        for k,v in s['env'].items():setattr(self.raw,k,copy.deepcopy(v))
        for k,values in s['observables'].items():
            for n,v in values.items():setattr(self.raw._observables[k],n,copy.deepcopy(v))
        for r,values in zip(self.raw.robots,s['robots']):
            for k,fields in values['parts'].items():
                for n,v in fields.items():setattr(r.part_controllers[k],n,copy.deepcopy(v))
            r.composite_controller._applied_action_dict=copy.deepcopy(values['composite_applied'])
            for k,v in values['grippers'].items():r.gripper[k].current_action=copy.deepcopy(v)
            for k,v in values['recent'].items():setattr(r,k,copy.deepcopy(v))
            r.torques=copy.deepcopy(values['torques'])
        self.obs=copy.deepcopy(s['obs']);random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng'])
        self.raw.rng.bit_generator.state=copy.deepcopy(s['env_rng']);self.raw.mulligan_peg_rng.set_state(s['peg_rng'])
        np.testing.assert_array_equal(self.integration(),s['integration'])
        return flatten(self.obs)

    def commands(self,commands,full_trace=False):
        trace=[];full=[]
        for action in commands:
            if self.raw.timestep>=400 or self.raw._check_success():break
            before=flatten(self.obs).astype(np.float32)
            self.obs,reward,done,info=self.env.step(np.asarray(action))
            state=self.integration();success=bool(info['success'])
            trace.append((before,np.array(action,dtype=np.float32),float(reward),success,int(self.raw.timestep),bytes.fromhex(digest(state))))
            if full_trace:full.append(state)
            if success or done:break
        return {'obs':flatten(self.obs),'success':bool(self.raw._check_success()),'step':int(self.raw.timestep),
                'trace':trace,'integration':full,'final_state_sha256':digest(self.integration())}

    def close(self):self.env.close()


def worker(pipe):
    env=None
    try:
        env=SquareState();pipe.send(('ok',True))
        while True:
            command,args=pipe.recv()
            if command=='close':break
            result=getattr(env,command)(*args)
            pipe.send(('ok',result))
    except BaseException:
        pipe.send(('error',traceback.format_exc()))
    finally:
        if env is not None:env.close()
        pipe.close()


class Farm:
    def __init__(self,lanes):
        self.pipes=[];self.processes=[]
        ctx=mp.get_context('spawn')
        for _ in range(lanes):
            a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(b,));p.start();b.close()
            self.pipes.append(a);self.processes.append(p)
        for p in self.pipes:self.receive(p)

    @staticmethod
    def receive(pipe):
        if not pipe.poll(600):raise TimeoutError('Simulator worker exceeded ten-minute response limit')
        state,value=pipe.recv()
        if state!='ok':raise RuntimeError(value)
        return value

    def call(self,name,args):
        assert len(args)==len(self.pipes)
        for p,a in zip(self.pipes,args):p.send((name,a))
        return [self.receive(p) for p in self.pipes]

    def close(self):
        for p in self.pipes:
            try:p.send(('close',[]))
            except (BrokenPipeError,EOFError):pass
        for p in self.processes:
            p.join(10)
            if p.is_alive():p.terminate();p.join()


class ReferencePolicy:
    def __init__(self,path,device='cpu'):
        import torch
        from mulligan.utils.load_pretrained import load_policy_from_checkpoint
        self.torch=torch;torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
        self.policy,self.norm,_=load_policy_from_checkpoint(path,device=device)
        self.device=device;self.policy.eval();self.policy.reset()
        assert self.policy.chunk_size==6 and self.policy.actor.config.horizon==8
        assert self.policy.actor.config.noise_scheduler_type=='DDIM'

    def noise(self,seeds,n=32):
        t=self.torch
        # CPU generator is explicitly scoped and identical across CPU/GPU and order.
        return t.cat([t.randn((n,8,7),generator=t.Generator(device='cpu').manual_seed(int(seed))) for seed in seeds]).to(self.device)

    def normalized_obs(self,observations):
        t=self.torch;x=t.as_tensor(np.asarray(observations),dtype=t.float32,device=self.device)
        assert x.ndim==2 and x.shape[1]==23
        z=(x-self.norm.state_mean)/self.norm.state_std
        return {'observation.state':z[:,:9],'observation.environment_state':z[:,9:]}

    def bank(self,observations,seeds,n=32,noise=None):
        t=self.torch;p=self.policy;b=len(observations);obs=self.normalized_obs(observations)
        from mulligan.training.normalization import zscore_to_actor_inputs
        robot,world=zscore_to_actor_inputs(self.norm,obs['observation.state'],obs['observation.environment_state'])
        diffusion_obs={'observation.state':robot[:,None].repeat_interleave(n,0),
                       'observation.environment_state':world[:,None].repeat_interleave(n,0)}
        eps=self.noise(seeds,n) if noise is None else noise
        assert tuple(eps.shape)==(b*n,8,7)
        with t.inference_mode():
            actions=p.actor.diffusion.generate_actions(diffusion_obs,noise=eps)
            # Match reference N,B ordering for the critics exactly.
            sampled=actions.reshape(b,n,-1).permute(1,0,2)
            state=p._build_flat_state(obs['observation.state'],obs['observation.environment_state'])
            expanded=p._expand_critic_state(state,n)
            qs=p._stack_critic_outputs(p.critics,expanded,sampled.reshape(n*b,42)).reshape(2,n,b).permute(2,1,0)
            aggregate=qs.min(-1).values
            normalized=actions.reshape(b,n,6,7)
            commands=self.norm.denormalize_action(normalized)
        return {'normalized':normalized.cpu().numpy(),'commands':commands.cpu().numpy(),
                'q_members':qs.cpu().numpy(),'scores':aggregate.cpu().numpy(),'choices':aggregate.argmax(1).cpu().numpy(),
                'noise_sha256':[digest(eps[i*n:(i+1)*n].cpu().numpy()) for i in range(b)]}

    def check_native(self,observation):
        return self.check_native_batch([observation])

    def check_native_batch(self,observations,n=32):
        t=self.torch;p=self.policy;p.config.num_action_samples=n;b=len(observations)
        # Compare the exact same GPU-native noise with the unmodified reference API.
        t.manual_seed(2026110117)
        if self.device.startswith('cuda'):t.cuda.manual_seed_all(2026110117)
        eps=t.randn((b*n,8,7),device=self.device)
        ours=self.bank(observations,[0]*b,n=n,noise=eps)
        t.manual_seed(2026110117)
        if self.device.startswith('cuda'):t.cuda.manual_seed_all(2026110117)
        with t.inference_mode():a,q,_,_=p._sample_and_evaluate_actions(self.normalized_obs(observations))
        native_actions=a.permute(1,0,2).reshape(b,n,6,7).cpu().numpy()
        errors={'normalized_actions':float(np.max(np.abs(native_actions-ours['normalized']))),
                'min_q':float(np.max(np.abs(q.T.cpu().numpy()-ours['scores'])))}
        assert max(errors.values())==0,errors
        p.reset()
        p.config.num_action_samples=32
        return errors


def trace_arrays(records):
    if not records:return {}
    return {'inputs':np.stack([r[0] for r in records]),'actions':np.stack([r[1] for r in records]),
            'rewards':np.array([r[2] for r in records],np.float32),'success':np.array([r[3] for r in records],bool),
            'steps':np.array([r[4] for r in records],np.int16),'integration_hashes':np.array([np.frombuffer(r[5],dtype=np.uint8) for r in records])}
