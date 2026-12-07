#!/usr/bin/env python3
"""Run the prespecified candidate-size secondary analysis after fresh64 audit."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import analyze_candidate_set_size as core

PROTOCOL_SHA256 = '8ed38df41d3fb4b4f7a0021235ff160fc248ae051e24b3bf220c1d0460679028'
IDS = list(range(69200, 69264))
FUTURES = list(range(100, 108))
REVISION = '07adc9ba220dd510659316c40900e2f5b3a1aea5'
MODEL = 'cb9265596e07b01c0072a87129cf3d4e14eb22e385e7dc2dd84380b0b392ae90'


def validate_protocol(path):
    core.require(core.sha(path) == PROTOCOL_SHA256, 'Frozen fresh64 secondary protocol identity')
    p = core.read(path)
    core.require(p['source_ids'] == IDS and p['future_ids'] == FUTURES, 'Complete fresh64 allocation')
    core.require(p['blocks'] == core.BLOCKS and p['candidate_counts'] == core.SIZES and p['methods'] == core.METHODS, 'Same subset rules and methods')
    core.require(not p['prior_results_seen'] and p['prior_pilot_results_seen'] and not p['interim_analysis'] and p['fixed_cohort_required'], 'Prospective secondary scope')
    core.require(p['bootstrap']['seed'] == core.SEED and p['bootstrap']['draws'] == core.DRAWS, 'Unchanged bootstrap rule')
    return p


def load_verified(run, audit_path, audit_sha256, protocol):
    run = Path(run)
    core.require(len(audit_sha256) == 64 and core.sha(audit_path) == audit_sha256, 'Explicit verified parent audit identity')
    audit = core.read(audit_path)
    core.require(audit.get('passed') is True and audit.get('scientific_verification_complete') is True, 'Passed completed parent scientific audit required')
    core.require(audit['allocated_sources']['fresh'] == IDS and audit['allocated_sources']['dev'] == [], 'Parent complete64 allocation without old development')
    core.require(audit['paired_futures']['fresh'] == FUTURES, 'Parent paired futures')
    core.require(sorted(int(p.name) for p in (run/'fresh').iterdir() if p.is_dir()) == IDS, 'All64 fresh sources, no additions or substitutions')
    provenance = {}
    def authenticated(name):
        path = run/name
        digest = core.sha(path)
        core.require(digest == audit['raw_inventory'][name], 'Authenticated raw file: '+name)
        provenance[name] = digest
        return path
    run_config = core.read(authenticated('protocol.json'))
    core.require(run_config['schema'] == 'dml-relative-refinement-v1' and run_config['sources']['fresh'] == IDS and run_config['sources']['dev'] == [], 'Frozen parent protocol allocation')
    core.require(run_config['relative_model_manifest_sha256'] == MODEL, 'Frozen parent model identity')
    lock = core.read(authenticated('run-lock.json'))
    core.require(lock['dml_revision'] == REVISION and lock['config_sha256'] == audit['config_sha256'], 'Frozen run revision and configuration')
    complete = core.read(authenticated('collection-complete.json'))
    core.require(complete['collection_complete'] is True and complete['all_allocated_ids']['fresh'] == IDS, 'Completed cohort before analysis')
    rows = []; hashes = {}
    for source in IDS:
        prefix = f'fresh/{source}/'
        def source_file(name):
            key = prefix+name; path = authenticated(key); hashes[key] = provenance[key]; return path
        receipt = core.read(source_file('complete.json'))
        core.require(receipt['source'] == source and receipt['role'] == 'fresh' and receipt['allocated'] is True and receipt['complete'] is True and receipt['futures'] == FUTURES, 'Source completion identity')
        core.require(receipt['config_sha256'] == audit['config_sha256'] and receipt['logical_slots'] == 18, 'Source configuration and slots')
        with np.load(source_file('outcomes.npz'), allow_pickle=False) as z: y = z['success'].copy()
        early = receipt['early_success']; core.require(type(early) is bool, 'Boolean early-success receipt')
        if early:
            core.require(y.shape == (18,8) and y.dtype == np.bool_ and y.all(), 'Early source retains success denominator')
            scores = {name:np.zeros(18) for name in core.SCORERS}; reps = np.zeros(18,dtype=np.int64); choice_lock = {}
        else:
            choice_lock = core.read(source_file('choice-lock.json'))
            with np.load(source_file('executable-bank.npz'), allow_pickle=False) as z: commands = z['commands'].copy(); reps = z['representatives'].copy()
            core.require(commands.shape == (18,6,7) and commands.dtype == np.float32 and np.isfinite(commands).all(), 'Executable commands')
            core.require(core.command_representatives(commands) == reps.tolist(), 'Exact command deduplication')
            with np.load(source_file('scores.npz'), allow_pickle=False) as z:
                scores = {name:z['scores_'+name].copy() for name in core.SCORERS}
                core.require(np.array_equal(scores['native'], z['native_q_members'].min(axis=1)), 'Native minimum Q')
            core.require(choice_lock['source'] == source and choice_lock['role'] == 'fresh' and choice_lock['futures'] == FUTURES, 'Pre-action lock identity')
            core.require(choice_lock['logical_slots'] == list(range(18)) and choice_lock['representatives'] == reps.tolist(), 'Pre-action command representatives')
        rows.append({'source':source,'early':early,'y':y,'scores':scores,'reps':reps,'lock':choice_lock})
    core.validation.validate_arrays(outcomes=np.array([r['y'] for r in rows]), scores_native=np.array([r['scores']['native'] for r in rows]), scores_foresight=np.array([r['scores']['foresight'] for r in rows]), scores_fierce=np.array([r['scores']['fierce'] for r in rows]), source_ids=np.array(IDS), allocated_source_ids=np.array(IDS), early_success=np.array([r['early'] for r in rows]), representatives=np.array([r['reps'] for r in rows]), future_ids=np.array(FUTURES))
    return rows, hashes, provenance, audit


def plot(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'nominal':'Nominal policy','native':'Native critic','foresight':'Foresight reconstruction','fierce':'FIERCE-inspired','uniform_expected':'Uniform expected','opposite_half_selector':'Outcome-informed (privileged)'}
    colors = {'nominal':'#333333','native':'#2473b7','foresight':'#c9771e','fierce':'#9960a8','uniform_expected':'#999999','opposite_half_selector':'#14846b'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(10.4,5.7))
    for name in core.METHODS:
        values = [100*result['sizes'][str(k)]['methods'][name]['success']['mean'] for k in core.SIZES]
        ax.plot(core.SIZES, values, label=labels[name], color=colors[name], linestyle='--' if name in ('nominal','uniform_expected','opposite_half_selector') else '-', marker=None if name=='nominal' else 'o', linewidth=2.4 if name=='opposite_half_selector' else 1.8, markersize=5)
    ax.set(xticks=core.SIZES, xlabel='Available logical candidate slots (includes nominal + neutral)', ylabel='Terminal success (%)', title='Candidate availability: fresh-cohort secondary replication')
    ax.grid(axis='y',alpha=.18); ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=10)
    fig.text(.08,.035,'64 fresh states × 8 paired futures; average over all 24 balanced expansion orders.\nPrespecified secondary analysis. Point estimates; paired uncertainty remains in the report.',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.08,right=.70,bottom=.20,top=.89)
    for ext in ('png','svg','pdf'): fig.savefig(output/('candidate-size-curve.'+ext),dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','audit','protocol','output'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--parent-audit-sha256',required=True)
    a = parser.parse_args(); core.require(not a.output.exists(),'Preserve all earlier outputs')
    p = validate_protocol(a.protocol)
    rows, hashes, provenance, parent = load_verified(a.run,a.audit,a.parent_audit_sha256,p)
    result = core.analyze(rows); core.parent_check(result,parent,rows)
    for name,digest in provenance.items(): core.require(core.sha(a.run/name)==digest,'Input changed during analysis: '+name)
    result.update(schema='dml-candidate-set-size-v1', created_utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=core.sha(a.protocol), parent_audit_sha256=a.parent_audit_sha256, script_sha256=core.sha(__file__), analysis_core_sha256=core.sha(core.__file__), validation_dependency_sha256=core.sha(core.validation.__file__), input_hashes=hashes, parent_provenance_hashes=provenance, source_ids=IDS, sources=len(IDS), futures=len(FUTURES), early_successes=sum(r['early'] for r in rows), bootstrap=p['bootstrap'], exploratory=False, prior_results_seen=False, prior_pilot_results_seen=True, analysis_role='prespecified_secondary_replication', new_simulator_trials=0, training=False, original_primary_unchanged=True, full18_parent_reproduction_passed=True)
    a.output.mkdir(parents=True)
    with (a.output/'results.json').open('x') as stream: json.dump(result,stream,indent=2,allow_nan=False); stream.write('\n')
    print(json.dumps({'output':str(a.output),'sources':len(rows),'status':'awaiting_independent_secondary_audit'}))


if __name__ == '__main__': main()
