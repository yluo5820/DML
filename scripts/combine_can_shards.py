"""Create an analysis-only cohort from complete, seed-disjoint collection shards.

Episode contents are symlinked without rewriting any snapshots, labels or IDs.
Each original manifest remains authoritative and is hashed in the cohort manifest.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from dml_pilot.engine import analyze, atomic_json, digest


def combine(shards, output):
    shards=[Path(s).resolve() for s in shards]; output=Path(output).resolve()
    if output.exists():
        raise ValueError('Choose a new cohort directory')
    manifests=[json.loads((s/'manifest.json').read_text()) for s in shards]
    first=manifests[0]
    def invariant(m):
        return {'config':{k:v for k,v in m['config'].items() if k not in ['seed','target_states','max_episodes']},
                'source_hash':m['source_hash'],'provenance':m['provenance']}
    if not first['config'].get('episode_id_from_seed') or any(invariant(m)!=invariant(first) for m in manifests):
        raise ValueError('Shards must use identical protocol/code/physics and global seed-based episode IDs')
    episodes=[]; seeds=set(); names=set()
    for shard,m in zip(shards,manifests):
        if not json.loads((shard/'summary.json').read_text())['complete']:
            raise ValueError('Incomplete shard')
        if list((shard/'episodes').glob('.partial-*')):
            raise ValueError('Uncommitted episode in shard')
        for path in sorted((shard/'episodes').glob('episode-*')):
            row=json.loads((path/'episode.json').read_text())
            if row['seed'] in seeds or path.name in names:
                raise ValueError('Duplicate episode ID or seed')
            seeds.add(row['seed']);names.add(path.name);episodes.append(path)
    if sorted(seeds)!=list(range(min(seeds),max(seeds)+1)):
        raise ValueError('This cohort requires a contiguous, predeclared seed range')
    config={**first['config'],'seed':min(seeds),'target_states':sum(m['config']['target_states'] for m in manifests),
            'max_episodes':sum(m['config']['max_episodes'] for m in manifests)}
    identity={'schema_version':1,'config':config,'provenance':first['provenance'],'source_hash':first['source_hash'],
              'cohort_kind':'analysis_only_composition_not_resumable_collection',
              'composition':[{'path':os.path.relpath(s,output),'manifest_sha256':hashlib.sha256((s/'manifest.json').read_bytes()).hexdigest(),
                              'fingerprint':m['fingerprint']} for s,m in zip(shards,manifests)]}
    (output/'episodes').mkdir(parents=True)
    atomic_json(output/'manifest.json',{**identity,'fingerprint':digest(identity)})
    for path in episodes:
        (output/'episodes'/path.name).symlink_to(os.path.relpath(path,output/'episodes'),target_is_directory=True)
    return analyze(output)


def main():
    p=argparse.ArgumentParser();p.add_argument('--shards',nargs='+',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(combine(a.shards,a.output),indent=2))


if __name__=='__main__':main()
