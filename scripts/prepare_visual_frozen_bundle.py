"""Archive only frozen models/development artifacts for fresh evaluation."""
import argparse
import json
from pathlib import Path
import shutil
from run_visual_frozen_evaluation import read, sha, write


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); out=a.output; out.mkdir(parents=True,exist_ok=False)
    base=Path('runs/paper-baselines-2026-11-06')
    fit=base/'completion-attempt3/fit'; source_data=base/'data'
    def copy(src,dst):
        dest=out/dst; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dest)
    copy(Path('configs/visual_baselines_local_2026-11-06.json'),'training-protocol.json')
    copy(base/'completion-attempt3/independent-audit/verification.json','local-verification.json')
    copy(Path('reports/paper-baselines-local-2026-11-06/execution-contract-verification.json'),'local-execution-contract.json')
    collection=read(source_data/'collection.json'); rows=[r for r in collection['sources'] if r['role']!='test']
    write(out/'development-collection.json',{**collection,'sources':rows,'original_collection_sha256':sha(source_data/'collection.json')})
    ids={r['source'] for r in rows}
    for row in rows:
        for name,h in row['files'].items():
            assert sha(source_data/'sources'/str(row['source'])/name)==h
        shutil.copytree(source_data/'sources'/str(row['source']),out/'development'/str(row['source']))
    for name in ('encoded','features'):
        manifest=read(fit/name/'manifest.json'); chosen=[r for r in manifest['sources'] if r['source'] in ids]
        for r in chosen:
            path=fit/name/f"{r['source']}.npz"
            assert sha(path)==r['cache_sha256' if name=='encoded' else 'sha256']
            copy(path,f"{name}/{r['source']}.npz")
        write(out/name/'manifest.json',{**manifest,'sources':chosen,'original_manifest_sha256':sha(fit/name/'manifest.json')})
    for name in ('heads','calibration'):
        shutil.copytree(fit/name,out/'fit'/name)
    for name in ('predictor.pt','complete.json','training.jsonl'):
        copy(fit/'predictor'/name,'fit/predictor/'+name)
    for name,expected in {'predictor':'6406ebb6e98f63b9d1582c2b4c3f9d9428e28f8973531037046f90dffbc5bf6c',
                          'foresight':'ede6c291aa137d1c45645d23aaa18dcac16e2e13fa9af91ae68bd9417ecd8c47',
                          'fierce_inspired':'d5e7c4d24b8b4330b6413a52d19d3477a47cd8852fd56c21d03af27908b721ef'}.items():
        path=out/'fit'/('predictor/predictor.pt' if name=='predictor' else f'heads/{name}.pt')
        assert sha(path)==expected
    shutil.copytree('runs/mulligan-pilot-2026-11-01-inputs',out/'inputs')
    write(out/'manifest.json',{'schema':'frozen-visual-evaluation-inputs-v1',
        'no_old_test_inputs_or_outcomes':True,'development_sources':sorted(ids),
        'files':{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}})
    print(json.dumps({'path':str(out),'manifest_sha256':sha(out/'manifest.json'),
                      'bytes':sum(p.stat().st_size for p in out.rglob('*') if p.is_file())}))


if __name__=='__main__':main()
