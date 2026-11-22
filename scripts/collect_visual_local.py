"""Fresh local RGB/command data for the declared visual baseline diagnostic.

Training/validation/calibration get natural-policy outcomes. Test sources stop
at the decision snapshot: candidate outcomes cannot be collected by this command.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np

from mulligan_runtime import ReferencePolicy, atomic_json, digest, flatten, seed_for
from preflight_visual_baselines import VisualSquare
from dml_pilot.paper_baselines.visual_world_model import sha256
from dml_pilot.paper_baselines.visual_data import assert_disjoint_sources


def progress_label(env):
    """Privileged TRAINING label from native task stages, never scorer input.

    This explicitly replaces unavailable Robometer labels in our adaptation.
    Scores are nonmonotone physical stage measurements, not elapsed-time labels.
    """
    before = env.integration().copy()
    success = bool(env.raw._check_success())
    stages = np.asarray(env.raw.staged_rewards(), dtype=np.float64)
    np.testing.assert_array_equal(before, env.integration())
    if not np.isfinite(stages).all(): raise ValueError('Nonfinite native stage reward')
    value = 1. if success else float(max(0., stages.max()))
    if not 0 <= value <= 1: raise ValueError('Progress label outside native range')
    return value, stages


def natural_seed(source, step):
    return seed_for('visual-local-prefix-v1' if step <= 60 else 'visual-local-continuation-v1', source, 0, step)


def collect_source(env, policy, source, role, output, config, identity):
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    obs = env.reset(source)
    states = [env.integration().copy()]; inputs = [obs.copy()]; commands = []
    frames, frame_steps, progress, stages = [], [], [], []
    bank_saved = False

    def capture():
        step = int(env.raw.timestep)
        if config['rgb_first_step'] <= step <= config['rgb_last_step']:
            frame_steps.append(step);frames.append(env.rgb())
            value, parts = progress_label(env)
            progress.append(value);stages.append(parts)

    def arrays():
        return {'rgb':np.asarray(frames,dtype=np.uint8).reshape(-1,256,256,3),
                'rgb_steps':np.asarray(frame_steps,dtype=np.int64),
                'progress':np.asarray(progress,dtype=np.float32),
                'progress_stages':np.asarray(stages,dtype=np.float64).reshape(-1,4),
                'commands':np.asarray(commands,dtype=np.float32).reshape(-1,7),
                'policy_inputs':np.asarray(inputs,dtype=np.float32),
                'integration':np.asarray(states,dtype=np.float64)}

    capture()
    while env.raw.timestep < config['horizon'] and not env.raw._check_success():
        step = int(env.raw.timestep)
        bank = policy.bank(np.asarray([obs]), [natural_seed(source,step)], n=config['candidates'])
        selected = int(bank['choices'][0])
        if step == config['decision_step']:
            np.savez_compressed(output/'prefix.npz',**arrays())
            with (output/'snapshot.pkl').open('xb') as stream: pickle.dump(env.snapshot(),stream)
            np.savez_compressed(output/'bank.npz',**{k:v for k,v in bank.items() if k!='noise_sha256'})
            lock={'source':source,'role':role,'step':step,'native_choice':selected,
                  'prefix_sha256':sha256(output/'prefix.npz'),'snapshot_sha256':sha256(output/'snapshot.pkl'),
                  'bank_sha256':sha256(output/'bank.npz'),'model_sha256':identity,
                  'actor_noise_sha256':bank['noise_sha256'][0],
                  'outcomes_started':False,'created_unix':time.time()}
            atomic_json(output/'pre_action_lock.json',lock);bank_saved=True
            if role=='test': break
        for action in bank['commands'][0,selected]:
            result=env.commands(np.asarray([action]))
            if not result['trace']:break
            commands.append(result['trace'][0][1]);obs=result['obs']
            states.append(env.integration().copy());inputs.append(obs.copy());capture()
            if result['success'] or result['step']>=config['horizon']:break
    early = bool(env.raw._check_success()) and env.raw.timestep <= config['decision_step']
    if role=='test':
        if not bank_saved:
            assert early
            np.savez_compressed(output/'prefix.npz',**arrays())
        summary={'source':source,'role':role,'complete':True,'phase':'prefix_only',
                 'early_success':early,'allocated':True,'eligible':not early,
                 'step':int(env.raw.timestep),'post_decision_outcomes_collected':False}
    else:
        np.savez_compressed(output/'episode.npz',**arrays())
        summary={'source':source,'role':role,'complete':True,'phase':'natural_complete',
                 'early_success':early,'allocated':True,'eligible':not early,
                 'success':bool(env.raw._check_success()),'terminal_step':int(env.raw.timestep),
                 'episode_sha256':sha256(output/'episode.npz')}
    summary.update(elapsed_seconds=time.monotonic()-started,model_sha256=identity,
                   model_xml_sha256=env.model_hash,final_integration_sha256=digest(env.integration()),
                   files={p.name:sha256(p) for p in output.iterdir() if p.is_file()})
    atomic_json(output/'complete.json',summary)
    return summary


def verify_recorded_episode(env, directory):
    """Replay recorded controls twice; instrumentation must be exactly inert."""
    summary=json.loads((directory/'complete.json').read_text())
    data=np.load(directory/'episode.npz',allow_pickle=False)
    rgb_index={int(step):i for i,step in enumerate(data['rgb_steps'])}
    for instrumented in (False,True):
        obs=env.reset(summary['source'])
        np.testing.assert_array_equal(env.integration(),data['integration'][0])
        np.testing.assert_array_equal(obs.astype(np.float32),data['policy_inputs'][0])
        for index,action in enumerate(data['commands']):
            result=env.commands(action[None])
            assert len(result['trace'])==1
            np.testing.assert_array_equal(result['trace'][0][1],action)
            np.testing.assert_array_equal(env.integration(),data['integration'][index+1])
            np.testing.assert_array_equal(result['obs'].astype(np.float32),data['policy_inputs'][index+1])
            if instrumented and index+1 in rgb_index:
                frame=rgb_index[index+1]
                np.testing.assert_array_equal(env.rgb(),data['rgb'][frame])
                value,parts=progress_label(env)
                np.testing.assert_array_equal(np.float32(value),data['progress'][frame])
                np.testing.assert_array_equal(parts,data['progress_stages'][frame])
        assert result['success']==summary['success']
    receipt={'passed':True,'source':summary['source'],'executed_commands':len(data['commands']),
             'exact_uninstrumented_replay':True,'exact_rgb_progress_and_physics_replay':True,
             'episode_sha256':sha256(directory/'episode.npz')}
    atomic_json(directory/'replay_verification.json',receipt)
    return receipt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['mps','cpu','cuda'],required=True)
    p.add_argument('--engineering',action='store_true')
    a=p.parse_args();config=json.loads(a.config.read_text())
    assert_disjoint_sources(**config['sources'],engineering=config['engineering_sources'])
    a.output.mkdir(parents=True,exist_ok=False)
    protocol_hash=sha256(a.config);atomic_json(a.output/'protocol.json',config)
    policy=ReferencePolicy(a.inputs/'divl/seed-1',device=a.device)
    identity=sha256(a.inputs/'divl/seed-1/policy.pt')
    assert identity==config['mulligan_policy_sha256']
    env=VisualSquare();rows=[];replay=[]
    allocation={'engineering':config['engineering_sources']} if a.engineering else config['sources']
    try:
        for role,ids in allocation.items():
            for source in ids:
                atomic_json(a.output/'status.json',{'state':'running','source':source,'role':role,
                    'completed_sources':len(rows),'protocol_sha256':protocol_hash,'updated_unix':time.time()})
                result=collect_source(env,policy,source,role,a.output/'sources'/str(source),config,identity)
                rows.append(result)
                print(json.dumps({k:result[k] for k in ('source','role','phase','elapsed_seconds')}),flush=True)
                if a.engineering:
                    replay.append(verify_recorded_episode(env,a.output/'sources'/str(source)))
                    print(json.dumps(replay[-1]),flush=True)
        atomic_json(a.output/'collection.json',{'passed':True,'engineering_only':a.engineering,
            'protocol_sha256':protocol_hash,'sources':rows,'test_outcomes_collected':False,
            'engineering_replay':replay})
        atomic_json(a.output/'status.json',{'state':'complete','completed_sources':len(rows)})
    except BaseException as error:
        atomic_json(a.output/'failure.json',{'type':type(error).__name__,'error':str(error),'completed_sources':len(rows)})
        raise
    finally:
        env.renderer.close();env.env.close()


if __name__=='__main__':main()
