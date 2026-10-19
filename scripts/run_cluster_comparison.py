"""CPU follow-through: collect validation, freeze choices, then collect final test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from combine_can_shards import combine
from dml_pilot.engine import atomic_json, load_records, source_hash
from dml_pilot.experiment import choose_configurations, compare_choices
from dml_pilot.training import sha256_file


def read(path):
    return json.loads(Path(path).read_text())


def audit_cohort(path, seeds, split, protocol):
    path=Path(path)
    manifest=read(path/'manifest.json')
    if manifest['config']['split']!=split or manifest['source_hash']!=source_hash():
        raise ValueError('Cohort split or source revision differs')
    for key,value in protocol['collection'].items():
        if manifest['config'][key]!=value:
            raise ValueError(f'Collection protocol changed: {key}')
    records,_=load_records(path)
    if len(records)!=6*len(seeds) or not read(path/'summary.json')['complete']:
        raise ValueError('Incomplete candidate cohort')
    seen=[]; reversals=0
    for episode in sorted((path/'episodes').glob('episode-*')):
        row=read(episode/'episode.json'); seen.append(row['seed'])
        if len(row['records'])!=6 or len(row['checks'])!=1 or row['ledger']['rejected_states']:
            raise ValueError('Incomplete episode or rejected state')
        bank=row['records']
        if set(r['candidate_id'] for r in bank)!=set(protocol['candidate_ids']):
            raise ValueError('Candidate bank changed')
        if next(r['success'] for r in bank if r['family']=='nominal')!=row['natural_success']:
            raise ValueError('Nominal branch differs from factual outcome')
        check=row['checks'][0]
        if not check['nominal_replay']['passed'] or check['nominal_replay']['maximum_error']!=0:
            raise ValueError('Nominal replay must be exact')
        if check['candidate_order']['checked']:
            reverse=check['candidate_order']['comparisons']; reversals+=1
            if len(reverse)!=6 or any(not r['passed'] or r['maximum_error']!=0 for r in reverse):
                raise ValueError('Candidate-order replay must be exact')
        source=read(episode/check['state_id']/'source.json')
        if source['snapshot_sha256']!=sha256_file(episode/check['state_id']/'snapshot.pkl'):
            raise ValueError('Snapshot checksum changed')
    if sorted(seen)!=list(seeds) or reversals!=4:
        raise ValueError('Missing/extra episodes or candidate-order checks')
    return {'episodes':len(seen),'branches':len(records),'exact_replays':len(seen),
            'reversed_banks':reversals,'status':'passed'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--training',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    output=Path(args.output).resolve(); output.mkdir(parents=True,exist_ok=True)
    lock=(output/'.writer.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    training=Path(args.training).resolve()
    if read(training/'status.json')['status']!='complete':
        raise ValueError('All six GPU fits must finish before comparison')
    protocol=read('configs/ice_experiment.json')
    frozen={'protocol':protocol,'protocol_sha256':sha256_file('configs/ice_experiment.json'),
            'evaluation_revision':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'training_manifest_sha256':sha256_file(training/'manifest.json'),
            'training_status':read(training/'status.json')}
    frozen_path=output/'frozen_protocol.json'
    if frozen_path.exists() and read(frozen_path)!=frozen:
        raise ValueError('Cannot resume a changed experiment')
    atomic_json(frozen_path,frozen)
    (output/'configs').mkdir(exist_ok=True); (output/'logs').mkdir(exist_ok=True)

    def run(command, name):
        with (output/'logs'/f'{name}.log').open('a') as log:
            subprocess.run([sys.executable,*map(str,command)],check=True,stdout=log,stderr=subprocess.STDOUT)

    def parallel(jobs, workers=4):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(run,cmd,name) for cmd,name in jobs]
            for f in futures:
                f.result()

    base=read('configs/can_friction_test_0.json')
    base.update(protocol['collection'])
    cal=output/'calibration'
    cal_config=output/'configs/calibration.json'
    atomic_json(cal_config,{**base,'split':'calibration'})

    def collect_split(label, natural_jobs=None, unlock=None):
        role=protocol['splits'][label]
        start,count=role['seed'],role['episodes']
        jobs=list(natural_jobs or []); shards=[]
        for i in range(4):
            n=count//4; shard=output/f'{label}-shard-{i}'; shards.append(shard)
            config={**base,'seed':start+i*n,'max_episodes':n,'target_states':n,'split':role['split']}
            if unlock:
                config['selection_receipt_sha256']=unlock
            cp=output/'configs'/f'{label}-{i}.json'
            if cp.exists() and read(cp)!=config:
                raise ValueError('Shard config changed')
            atomic_json(cp,config)
            jobs.append((['-m','dml_pilot','collect','--config',cp,'--output',shard,'--resume'],f'collect-{label}-{i}'))
        parallel(jobs)
        cohort=output/label
        if not cohort.exists():
            combine(shards,cohort)
        else:
            composition=read(cohort/'manifest.json')['composition']
            if [r['manifest_sha256'] for r in composition]!=[sha256_file(s/'manifest.json') for s in shards]:
                raise ValueError('Composed cohort sources changed')
        audit=audit_cohort(cohort,range(start,start+count),role['split'],protocol)
        atomic_json(output/f'{label}-audit.json',audit)
        return cohort

    cal_role=protocol['splits']['calibration']
    validation=collect_split('validation', [(['scripts/collect_diffusion_natural.py','--config',cal_config,
        '--episodes',cal_role['episodes'],'--seed',cal_role['seed'],'--output',cal,'--resume'],'collect-calibration')])
    cal_summary=read(cal/'summary.json')
    cal_seeds=sorted(read(path/'episode.json')['seed'] for path in cal.glob('episode-*'))
    if not cal_summary['complete'] or cal_seeds!=list(range(cal_role['seed'],cal_role['seed']+cal_role['episodes'])):
        raise ValueError('Incomplete or changed calibration cohort')

    def evaluate(cohort,label):
        jobs=[]; identities={}
        for budget in protocol['budgets']:
            dest=output/f'{label}-scores-{budget}'
            identity={'training_manifest':sha256_file(training/f'budget-{budget}/manifest.json'),
                      'training_summary':sha256_file(training/f'budget-{budget}/summary.json'),
                      'calibration_manifest':sha256_file(cal/'manifest.json'),
                      'cohort_manifest':sha256_file(cohort/'manifest.json'),
                      'evaluator':sha256_file('scripts/evaluate_can_baselines.py'),
                      'source_hash':source_hash()}
            identities[budget]=identity
            receipt=dest/'receipt.json'
            if receipt.exists():
                saved=read(receipt)
                if (saved['identity']!=identity or any(sha256_file(dest/k)!=v for k,v in saved['outputs'].items())):
                    raise ValueError('Scored inputs or outputs changed')
                continue
            if label=='validation' and (output/'selection.json').exists():
                raise ValueError('Locked validation score receipt is missing')
            jobs.append((['scripts/evaluate_can_baselines.py','--training',training/f'budget-{budget}',
                         '--calibration',cal,'--test',cohort,'--expected-split',protocol['splits'][label]['split'],
                         '--output',dest],f'score-{label}-{budget}'))
        parallel(jobs,3)
        for budget in protocol['budgets']:
            dest=output/f'{label}-scores-{budget}'
            if not (dest/'receipt.json').exists():
                atomic_json(dest/'receipt.json',{'identity':identities[budget],
                    'outputs':{k:sha256_file(dest/k) for k in ['comparison.json','raw_scores.json']}})
        reports={b:read(output/f'{label}-scores-{b}/comparison.json') for b in protocol['budgets']}
        role=protocol['splits'][label]
        for report in reports.values():
            if (report['test_episode_seeds']!=list(range(role['seed'],role['seed']+role['episodes']))
                    or report['calibration_episode_seeds']!=cal_seeds
                    or report['omitted_calibration_episodes'] or report['omitted_test_episodes']):
                raise ValueError('Missing fixed-time queries; preserve and inspect rather than replace episodes')
        return reports

    reports=evaluate(validation,'validation')
    selection={'status':'locked','protocol_sha256':frozen['protocol_sha256'],
        'validation_report_sha256':{str(b):sha256_file(output/f'validation-scores-{b}/comparison.json') for b in protocol['budgets']},
        'choices':choose_configurations(reports),'validation_branch_label_budget':384}
    selection_path=output/'selection.json'
    if selection_path.exists():
        previous=read(selection_path)
        if previous!=selection:
            raise ValueError('Locked selection changed; final test must remain isolated')
        selection=previous
    else:
        atomic_json(selection_path,selection)
    # No test episode is collected until the selection receipt has been saved.
    final=collect_split('test',unlock=sha256_file(selection_path))
    test_reports=evaluate(final,'test')
    raw={b:read(output/f'test-scores-{b}/raw_scores.json') for b in protocol['budgets']}
    comparison=compare_choices(raw,selection['choices'])
    atomic_json(output/'result.json',{'status':'complete','selection':selection,'primary_comparison':comparison,
        'test_reports':{str(b):str(output/f'test-scores-{b}/comparison.json') for b in test_reports},
        'limitations':['One task, policy and friction shift; modest test cohort.',
                       'One continuation per candidate; no repeated closed-loop intervention claim.']})
    def description(choice):
        return 'diffusion loss' if choice['method']=='diffusion_loss' else f"RND at {choice['budget']:,} updates (three seeds)"
    low,high=comparison['paired_episode_bootstrap_95pct']
    (output/'README.md').write_text(
        '# First cluster detector comparison\n\n'
        f"Validation selected {description(selection['choices']['by_monitoring'])} by failure AUROC and "
        f"{description(selection['choices']['by_utility'])} by action-selection success.\n\n"
        f"On 128 fresh final episodes, mean selected-action success was "
        f"{comparison['mean_success']['by_monitoring']:.1%} and {comparison['mean_success']['by_utility']:.1%}, respectively. "
        f"The paired utility-minus-monitoring difference was {comparison['utility_minus_monitoring']*100:.2f} percentage points "
        f"(95% episode-bootstrap interval: {low*100:.2f} to {high*100:.2f}).\n\n"
        'RND outcomes average all three training seeds; uncertainty is conditional on those fits. '
        'This is a modest single-task study with one continuation per candidate.\n\n'
        'See [full results](result.json), [locked choices](selection.json), and '
        '[frozen protocol](frozen_protocol.json). Per-budget monitoring and action-selection '
        'tables, scores, collection audits and logs are retained alongside these files.\n')
    print(json.dumps(comparison,indent=2))


if __name__=='__main__':
    main()
