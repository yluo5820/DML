"""Fetch only approved, pinned, hash-verified reference checkpoints anonymously."""
from pathlib import Path
import argparse
import hashlib
import json


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from huggingface_hub import hf_hub_download
    models=json.loads((a.source/'release/models.json').read_text())['models'];a.output.mkdir(parents=True,exist_ok=True)
    receipt={'source_revision':'bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8','files':[]}
    pins={'idql':'e4c8346e99eddb0e6e59dfee58a3cbdd9d160368','divl':'cfde1ce3b7d40de46995fc8b335708f46c817442'}
    for arm,revision in pins.items():
        repo='mulligan/sim-square-narrow-r01-baseline-'+arm;m=next(m for m in models if m['repo']==repo)
        assert m['revision']==revision
        c=next(c for c in m['checkpoints'] if c['subfolder']=='seed-1')
        for f in c['files']:
            path=Path(hf_hub_download(repo_id=repo,filename=f['path'],revision=revision,local_dir=a.output/arm,token=False))
            h=hashlib.sha256(path.read_bytes()).hexdigest();assert h==f['sha256'] and path.stat().st_size==f['size']
            receipt['files'].append({'path':str(path.relative_to(a.output)),'repo':repo,'revision':revision,'sha256':h,'bytes':path.stat().st_size})
            print('verified',arm,f['path'],flush=True)
    (a.output/'manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
