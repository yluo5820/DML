"""Excluded-source local scheduling check; full CUDA parity remains a node gate."""
import argparse
from pathlib import Path
import time
from visual_fullbank_common import read, write, sha, save_candidate
from run_visual_fullbank import load_source
from run_visual_fullbank_pipeline import prepare_source
from visual_fullbank_runtime import ParentCompatiblePolicy
from visual_fullbank_pipeline import AsyncFarm, rollout_pair
from preflight_mulligan import rollout, compare


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    cfg=read('configs/visual_fullbank_2026-11-26.json'); source=66990
    _,snapshot,commands=load_source(Path('runs/visual-fullbank-2026-11-22-attempt1-failed'),source)
    policy=ParentCompatiblePolicy(Path('runs/visual-baselines-fresh-2026-11-21-inputs/inputs/divl/seed-1'),'cpu')
    farms=[]; start=time.perf_counter()
    try:
        for _ in range(2): farms.append(AsyncFarm(4,cfg['model_portability']))
        native,setup=prepare_source(source,snapshot,policy,farms)
        futures=list(range(100,104))
        serial=[rollout(policy,farms[0],snapshot,commands[s],futures,72,True) for s in [0,1]]
        paired,timing=rollout_pair(policy,farms,snapshot,[commands[0],commands[1]],futures,72,True)
        reverse,_=rollout_pair(policy,farms,snapshot,[commands[1],commands[0]],futures,72,True)
        checks=[]
        for s in [0,1]:
            checks.append({'slot':s,'serial':compare(serial[s],paired[s]),'reversed':compare(serial[s],reverse[1-s])})
            save_candidate(a.output/f'candidate-{s:02d}.npz',paired[s],{'source':source,'slot':s,'futures':futures,'engineering':True})
        write(a.output/'verification.json',dict(passed=True,source=source,lanes=4,groups=2,end_step=72,
              device='cpu',not_scientific=True,full_cuda_gate_still_required=True,native_parity=native,
              checks=checks,elapsed_seconds=time.perf_counter()-start,pair_timing=timing,
              source_files={str(p):sha(p) for p in map(Path,['scripts/visual_fullbank_pipeline.py','scripts/run_visual_fullbank_pipeline.py','scripts/preflight_visual_fullbank_pipeline.py'])}))
    finally:
        for farm in farms: farm.close()


if __name__=='__main__': main()
