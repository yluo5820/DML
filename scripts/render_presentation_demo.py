"""Render a recorded-development Can example; never use the new test cohort.

Replay the original pilot's saved action sequences from its saved simulator
state. Every replayed observation must match the original within 1e-5, and
terminal outcomes must agree. This tolerance accommodates float32 features.
The selected example is illustrative, not a new estimate.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dml_pilot.diffusion_backend import DiffusionBackend
from dml_pilot.engine import atomic_json


def font(size):
    import matplotlib.font_manager
    return ImageFont.truetype(matplotlib.font_manager.findfont('DejaVu Sans'),size)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=4004)
    parser.add_argument('--output',default='reports/presentation-detector-2026-10-29/demo')
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'receipt.json').exists(): raise ValueError('Preserve the completed demo and use another output')
    old=Path('runs/can-friction-test/episodes')/f'episode-{args.seed:05d}'/'episode.json'
    previous=json.loads(old.read_text());old_bank={r['candidate_id']:r for r in previous['records']}
    backend=DiffusionBackend('artifacts/checkpoints/can_ph_diffusion_transformer.ckpt',
        'artifacts/upstream/diffusion_policy','configs/can_diffusion_env.json',difficulty={'grip_friction_scale':.07})
    state_dir=old.parent/f'episode-{args.seed:05d}-step-0040'
    source_record=json.loads((state_dir/'source.json').read_text())
    snapshot_bytes=(state_dir/'snapshot.pkl').read_bytes()
    assert hashlib.sha256(snapshot_bytes).hexdigest()==source_record['snapshot_sha256']
    # This is a trusted artifact created by this repository's earlier pilot.
    snapshot=pickle.loads(snapshot_bytes)
    backend.reset(args.seed)
    outcomes={}
    for name in ['nominal','policy_sample_2']:
        with np.load(state_dir/f'{name}.npz',allow_pickle=False) as stored:
            outcomes[name]={key:stored[key] for key in ['observations','actions']}
        assert len(outcomes[name]['actions'])==old_bank[name]['elapsed_steps']
    backend.restore(snapshot)
    renderer=mujoco.Renderer(backend._raw.sim.model._model,height=480,width=640)
    option=mujoco.MjvOption();option.geomgroup[0]=0
    def frame():
        before=backend.state_vector().copy()
        renderer.update_scene(backend._raw.sim.data._data,camera='agentview',scene_option=option)
        pixels=renderer.render().copy()
        np.testing.assert_array_equal(before,backend.state_vector())
        return Image.fromarray(pixels)
    source=frame();source.save(out/'same-source-state.png')
    images={};matches={}
    for name,result in outcomes.items():
        backend.restore(snapshot);selected={40:source.copy()};max_error=0.
        renderer=mujoco.Renderer(backend._raw.sim.model._model,height=480,width=640)
        for index,action in enumerate(result['actions']):
            observation,success,done=backend.step(action)
            max_error=max(max_error,float(np.max(np.abs(observation-result['observations'][index]))))
            np.testing.assert_allclose(observation,result['observations'][index],rtol=0,atol=1e-5)
            step=41+index
            if step in {48,80,120} or index==len(result['actions'])-1:
                selected[step]=frame()
        assert bool(success)==old_bank[name]['success']
        for step,img in selected.items(): img.save(out/f'{name}-step-{step:03d}.png')
        images[name]=selected;matches[name]={'observation_replay_tolerance':1e-5,'maximum_observation_difference':max_error,'success':bool(success),
                                          'final_step':step,'frames':sorted(selected)}
    # Three panels communicate the branching idea without a long video.
    width=640;top=105;bottom=98
    canvas=Image.new('RGB',(3*width,top+480+bottom),'white');draw=ImageDraw.Draw(canvas)
    panels=[('Same saved state','Decision point at 2.0 s',source),
            ('Nominal continuation','Failure at the shared 20 s deadline',images['nominal'][max(images['nominal'])]),
            ('Alternative chunk + same policy',f"Success at {matches['policy_sample_2']['final_step']/20:.1f} s",images['policy_sample_2'][max(images['policy_sample_2'])])]
    for i,(title,subtitle,img) in enumerate(panels):
        draw.text((i*width+24,20),title,fill='#172d3d',font=font(30))
        draw.text((i*width+24,65),subtitle,fill='#53616c',font=font(23))
        canvas.paste(img,(i*width,top))
    draw.text((24,top+502),'One 0.4 s action chunk changes; both branches then resume the same frozen policy.',fill='#172d3d',font=font(27))
    draw.text((24,top+543),f'Illustrative example selected from an earlier pilot (seed {args.seed}); not a new performance or generalization result.',fill='#53616c',font=font(23))
    canvas.save(out/'can-branching-demo.png')
    atomic_json(out/'receipt.json',{'status':'complete','seed':args.seed,'source_step':40,
        'example_selection':'Outcome-selected illustration from the earlier local pilot; diffusion loss selected policy_sample_2 in that pilot.',
        'original_episode_sha256':hashlib.sha256(old.read_bytes()).hexdigest(),
        'original_snapshot_sha256':source_record['snapshot_sha256'],
        'original_branch_files_sha256':{name:hashlib.sha256((state_dir/f'{name}.npz').read_bytes()).hexdigest() for name in outcomes},
        'original_saved_actions_replayed':True,
        'rendered_replays':matches,'renderer_does_not_change_integration_state':True,
        'collision_geometries_hidden':True,'new_detector_test_data_used':False})
    backend.close()
    print(json.dumps({'status':'complete','output':str(out),'outcomes':matches}),flush=True)


if __name__=='__main__': main()
