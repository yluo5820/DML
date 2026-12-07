#!/usr/bin/env python3
"""Outcome-blind candidate-availability curves on the verified refinement bank."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import audit_policy_refinement as validation
from dml_pilot.policy_refinement import command_representatives

PARENT = '0c0669eb528c34ed69c7bde1fc11b6238e4ac15e6b66e24a9506ff8a35b21876'
BLOCKS = [[2,3,10,11],[4,5,12,13],[6,7,14,15],[8,9,16,17]]
SIZES = [2,6,10,14,18]
METHODS = ['nominal','native','foresight','fierce','uniform_expected','opposite_half_selector']
SCORERS = METHODS[1:4]
IDS = list(range(69100,69132))
SEED, DRAWS = 2026120701, 10000

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text())

def require(value,message):
    if not value:raise ValueError(message)

def subsets(size):
    require(size in SIZES,'Declared candidate count')
    return [sorted([0,1]+[s for b in group for s in BLOCKS[b]])
            for group in itertools.combinations(range(4),(size-2)//4)]

def validate_protocol(p):
    require(p['schema']=='dml-refinement-candidate-size-protocol-v1','Protocol schema')
    require(p['source_ids']==IDS and p['future_ids']==list(range(100,108)),'All fresh sources/futures')
    require(p['blocks']==BLOCKS and p['candidate_counts']==SIZES and p['fixed_controls']==[0,1],'Fixed balanced subsets')
    require(p['nested_block_orders']==[list(x) for x in itertools.permutations(range(4))],'All24 outcome-blind orders')
    require(p['methods']==METHODS and p['scorers']=={'native':'maximize_minimum_Q','foresight':'minimize_risk','fierce':'minimize_risk'},'Frozen methods')
    require(p['bootstrap']=={'unit':'source_after_averaging_subset_orders_and_futures','draws':DRAWS,'seed':SEED,'interval':.95},'Frozen source bootstrap')
    require(p['parent_audit_sha256']==PARENT and p['prior_results_seen'] and p['new_simulator_trials']==0 and not p['training'] and not p['new_relative_absolute_heads_included'],'Exploratory scope')

def load_verified(run,audit_path,protocol):
    run=Path(run);audit=read(audit_path)
    require(sha(audit_path)==PARENT and audit['passed'] and audit['scientific_verification_complete'],'Passed parent audit')
    require(sorted(int(p.name) for p in (run/'fresh').iterdir())==IDS,'No missing or extra fresh states')
    rows=[];hashes={}
    for source in IDS:
        folder=run/'fresh'/str(source)
        for name in ['complete.json','choice-lock.json','executable-bank.npz','scores.npz','outcomes.npz']:
            key=(folder/name).relative_to(run).as_posix();digest=sha(folder/name)
            require(digest==audit['raw_inventory'][key],'Raw identity '+key);hashes[key]=digest
        receipt=read(folder/'complete.json');lock=read(folder/'choice-lock.json')
        require(receipt['complete'] and receipt['source']==source and receipt['role']=='fresh' and receipt['allocated'] and receipt['futures']==protocol['future_ids'],'Source completion identity')
        with np.load(folder/'outcomes.npz',allow_pickle=False) as z:y=z['success'].copy()
        with np.load(folder/'executable-bank.npz',allow_pickle=False) as z:commands=z['commands'].copy();reps=z['representatives'].copy()
        require(command_representatives(commands)==reps.tolist(),'Exact recorded command equivalence')
        with np.load(folder/'scores.npz',allow_pickle=False) as z:scores={name:z['scores_'+name].copy() for name in SCORERS}
        rows.append({'source':source,'early':receipt['early_success'],'y':y,'scores':scores,'reps':reps,'lock':lock})
    validation.validate_arrays(outcomes=np.array([r['y'] for r in rows]),scores_native=np.array([r['scores']['native'] for r in rows]),scores_foresight=np.array([r['scores']['foresight'] for r in rows]),scores_fierce=np.array([r['scores']['fierce'] for r in rows]),source_ids=np.array(IDS),allocated_source_ids=np.array(IDS),early_success=np.array([r['early'] for r in rows]),representatives=np.array([r['reps'] for r in rows]),future_ids=np.arange(100,108))
    return rows,hashes,audit

def winner(slots,signal): return min(slots,key=lambda i:(-float(signal[i]),i))

def evaluate_subset(y,scores,reps,slots,early=False):
    y=np.asarray(y,dtype=np.int64);f=y.shape[1];half=f//2
    require(f%2==0 and f>0,'Two equal future halves')
    picks={'nominal':0}
    for name in SCORERS:picks[name]=0 if early else winner(slots,np.asarray(scores[name])*(1 if name=='native' else -1))
    cross=[0,0] if early else [winner(slots,y[:,:half].sum(1)),winner(slots,y[:,half:].sum(1))]
    vectors={name:y[pick] for name,pick in picks.items()}
    vectors['opposite_half_selector']=np.concatenate([y[cross[1],:half],y[cross[0],half:]])
    vectors['uniform_expected']=y[slots].sum(0)
    nominal=y[0];nums={};den={};rescues={};losses={}
    for name,v in vectors.items():
        mult=len(slots) if name=='uniform_expected' else 1
        nums[name]=int(v.sum());den[name]=f*mult
        rescues[name]=int(v[nominal==0].sum());losses[name]=int((mult-v)[nominal==1].sum())
    picks['opposite_half_selector']=cross
    return {'slots':slots,'choices':picks,'success_numerators':nums,'denominators':den,'rescues':rescues,'losses':losses,'unique_executables':len(set(int(reps[i]) for i in slots))}

def summary(numerators,denominator,indices,contrast=False):
    v=np.asarray(numerators,dtype=np.int64);n=len(v);den=int(denominator)
    boot=v[indices].sum(1)/(n*den)
    out={'mean':float(v.sum()/(n*den)),'interval_95':np.quantile(boot,[.025,.975]).tolist(),'source_values':(v/den).tolist(),'source_numerators':v.tolist(),'source_denominator':den}
    if contrast:out.update(sources_improved=int((v>0).sum()),sources_worsened=int((v<0).sum()),sources_tied=int((v==0).sum()))
    return out

def difference(a,b,indices):
    an=np.asarray(a['source_numerators'],dtype=np.int64);bn=np.asarray(b['source_numerators'],dtype=np.int64)
    return summary(an*b['source_denominator']-bn*a['source_denominator'],a['source_denominator']*b['source_denominator'],indices,True)

def analyze(rows,draws=DRAWS,seed=SEED):
    n=len(rows);f=rows[0]['y'].shape[1];idx=np.random.default_rng(seed).integers(0,n,(draws,n))
    records=[]
    for row in rows:
        records.append({'source':row['source'],'early_success':bool(row['early']),'representatives':row['reps'].tolist(),'sizes':{str(k):{'subsets':[evaluate_subset(row['y'],row['scores'],row['reps'],slots,row['early']) for slots in subsets(k)]} for k in SIZES}})
    sizes={}
    for k in SIZES:
        count=len(subsets(k));repeat=24//count;methods={};unique=[];all_unique=[]
        for record in records:
            u=[a['unique_executables'] for a in record['sizes'][str(k)]['subsets']];unique.append(sum(u)/count);all_unique+=u
        for name in METHODS:
            nums=[repeat*sum(a['success_numerators'][name] for a in record['sizes'][str(k)]['subsets']) for record in records]
            mult=k if name=='uniform_expected' else 1
            methods[name]={'success':summary(nums,24*f*mult,idx),'expected_rescues_vs_nominal':sum(repeat*sum(a['rescues'][name] for a in record['sizes'][str(k)]['subsets']) for record in records)/(24*mult),'expected_lost_successes_vs_nominal':sum(repeat*sum(a['losses'][name] for a in record['sizes'][str(k)]['subsets']) for record in records)/(24*mult)}
        for name in METHODS:methods[name]['versus_nominal']=difference(methods[name]['success'],methods['nominal']['success'],idx)
        sizes[str(k)]={'candidate_count':k,'distinct_subsets':count,'order_multiplicity':repeat,'methods':methods,'unique_executables':{'source_values':unique,'mean':float(np.mean(unique)),'min':min(all_unique),'max':max(all_unique)}}
    contrasts={'full18_minus_small6':{name:difference(sizes['18']['methods'][name]['success'],sizes['6']['methods'][name]['success'],idx) for name in METHODS},'adjacent':{f'{b}_minus_{a}':{name:difference(sizes[str(b)]['methods'][name]['success'],sizes[str(a)]['methods'][name]['success'],idx) for name in METHODS} for a,b in zip(SIZES[:-1],SIZES[1:])}}
    return {'source_records':records,'sizes':sizes,'contrasts':contrasts}

def parent_check(result,audit,rows):
    methods=audit['statistics']['fresh']['banks']['union']['methods']
    for name in METHODS:
        require(result['sizes']['18']['methods'][name]['success']['source_values']==methods[name]['success']['source_values'],'Exact full-bank parent utility: '+name)
    for record,row in zip(result['source_records'],rows):
        choices=record['sizes']['18']['subsets'][0]['choices']
        if not row['early']:
            for name in ['nominal',*SCORERS]:require(choices[name]==row['lock']['choices'][name],'Original pre-action choice: '+name)

def plot(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels={'nominal':'Nominal policy','native':'Native critic','foresight':'Foresight reconstruction','fierce':'FIERCE-inspired','uniform_expected':'Uniform expected','opposite_half_selector':'Outcome-informed (privileged)'}
    colors={'nominal':'#333333','native':'#2473b7','foresight':'#c9771e','fierce':'#9960a8','uniform_expected':'#999999','opposite_half_selector':'#14846b'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10.4,5.7))
    for name in METHODS:
        v=[100*result['sizes'][str(k)]['methods'][name]['success']['mean'] for k in SIZES]
        ax.plot(SIZES,v,label=labels[name],color=colors[name],linestyle='--' if name in ('nominal','uniform_expected','opposite_half_selector') else '-',marker=None if name=='nominal' else 'o',linewidth=2.4 if name=='opposite_half_selector' else 1.8,markersize=5)
    ax.set(xticks=SIZES,xlabel='Available logical candidate slots (includes nominal + neutral)',ylabel='Terminal success (%)',title='More available refinements: opportunity versus learned selection')
    ax.grid(axis='y',alpha=.18);ax.set_ylim(62,83);ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=10)
    fig.text(.08,.035,'32 previously evaluated states × 8 paired futures; average over all 24 balanced expansion orders.\nExploratory reuse of fixed banks. Point estimates; uncertainty and all paired contrasts are in the report.',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.08,right=.70,bottom=.20,top=.89)
    for extension in ('png','svg','pdf'):fig.savefig(output/('candidate-size-curve.'+extension),dpi=180)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','audit','protocol','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),'Preserve prior output')
    protocol=read(a.protocol);validate_protocol(protocol);rows,hashes,audit=load_verified(a.run,a.audit,protocol)
    result=analyze(rows);parent_check(result,audit,rows)
    for key,digest in hashes.items():require(sha(a.run/key)==digest,'Inputs changed during analysis')
    result.update(schema='dml-candidate-set-size-v1',created_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(a.protocol),parent_audit_sha256=sha(a.audit),script_sha256=sha(__file__),validation_dependency_sha256=sha(validation.__file__),input_hashes=hashes,source_ids=IDS,sources=32,futures=8,early_successes=sum(r['early'] for r in rows),bootstrap=protocol['bootstrap'],exploratory=True,prior_results_seen=True,new_simulator_trials=0,training=False,original_primary_unchanged=True,full18_parent_reproduction_passed=True)
    a.output.mkdir(parents=True)
    with (a.output/'results.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    plot(result,a.output)
    print(json.dumps({'output':str(a.output),'sources':32,'full18_parent_reproduction_passed':True,'curve':{k:{name:round(100*v['success']['mean'],4) for name,v in row['methods'].items()} for k,row in result['sizes'].items()}}))

if __name__=='__main__':main()
