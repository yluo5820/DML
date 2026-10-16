"""Publication-style static figures for the completed local pilot."""
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('.cache/matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('reports/can-friction-baselines-2026-10-16')
r=json.loads((root/'comparison.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'savefig.bbox':'tight'})
names=list(r['monitoring'])
def color(n):
    return '#226eaa' if n.startswith('RND') else '#8c59a0' if n.startswith('logpZO') else '#d27b2d' if n=='diffusion_loss' else '#63766c'
def label(n):
    return n.replace('diffusion_loss','Diffusion loss').replace('STAC_MMD','STAC').replace('_',' · seed ')
fig,axes=plt.subplots(1,2,figsize=(11,5.2),gridspec_kw={'width_ratios':[1.15,1]})
for i,n in enumerate(names):
    row=r['monitoring'][n]; v=row['failure_AUROC']; lo,hi=row['failure_AUROC_episode_bootstrap_95pct']
    axes[0].errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color=color(n),capsize=3)
axes[0].axvline(.5,color='#aaa',ls='--',lw=1)
axes[0].set(yticks=range(len(names)),yticklabels=[label(n) for n in names],xlim=(0,1),xlabel='Failure AUROC · episode bootstrap 95% interval',title=f'Early monitoring at step {r["query_step"]}')
axes[0].invert_yaxis()
d=r['decisions']; ns=list(d['scorers'])
for i,n in enumerate(ns):
    row=d['scorers'][n]
    value=100*row['difference_vs_nominal']
    lo,hi=np.asarray(row['difference_vs_nominal_ci95'])*100
    axes[1].errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt='o',color=color(n),capsize=3)
for key,c,style in [('nominal','#333','--'),('random','#aaa',':'),('hindsight_best','#44805b','-.')]:
    axes[1].axvline(100*(d['baselines'][key]-d['baselines']['nominal']),color=c,ls=style,lw=1.5,label=key.replace('_',' ').capitalize())
axes[1].set(yticks=range(len(ns)),yticklabels=[label(n) for n in ns],xlabel='Change vs nominal (percentage points)\nPaired episode bootstrap 95% interval',title=f'{d["n_states"]} states · {d["n_candidates_per_state"]} candidates each')
axes[1].invert_yaxis();axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=3,fontsize=8)
fig.suptitle('Can grip-friction stress test · preliminary held-out comparison',fontsize=14)
fig.tight_layout();fig.savefig(root/'baseline_comparison.png',dpi=180);fig.savefig(root/'baseline_comparison.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,3.4))
for ax,method in zip(axes,['RND','logpZO']):
    for seed in r['training']['seeds']:
        t=json.loads((Path('runs/can-baselines-b8')/f'{method}-{seed}-trace.json').read_text())
        ax.plot([v['step'] for v in t],[v['validation_loss'] for v in t],label=f'Seed {seed}')
    ax.set(title=method,xlabel='Optimizer updates',ylabel='Successful-episode validation loss',yscale='log');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(root/'training_curves.png',dpi=180);fig.savefig(root/'training_curves.pdf');plt.close(fig)

# An illustrative pair chosen after evaluation; it does not select test cases or alter metrics.
if r['recovery_cases']:
    case=r['recovery_cases'][0]
    state=Path('runs/can-friction-test/episodes')/case['source_episode_id']/case['state_id']
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for cid,c,title in [('nominal','#b4524d','Original action · failure'),
                        (case['successful_alternatives'][0],'#287c64','Alternative · success')]:
        with np.load(state/(cid+'.npz')) as trajectory:
            pos=trajectory['observations'][:,:3]
        axes[0].plot(pos[:,0],pos[:,1],color=c,label=title,lw=2)
        axes[0].scatter(pos[0,0],pos[0,1],color=c,marker='o',s=20)
        axes[0].scatter(pos[-1,0],pos[-1,1],color=c,marker='x',s=35)
        axes[1].plot((np.arange(len(pos))+r['query_step']+1)/20,pos[:,2],color=c,label=title,lw=2)
    axes[0].set(xlabel='World x (m)',ylabel='World y (m)',title='Can motion from the same saved state',aspect='equal')
    axes[1].set(xlabel='Episode time (s)',ylabel='Can height (m)',title='One realized continuation per action')
    axes[1].legend(fontsize=8)
    fig.suptitle(case['state_id']+' · '+case['successful_alternatives'][0],fontsize=10)
    fig.tight_layout();fig.savefig(root/'recovery_example.png',dpi=180);fig.savefig(root/'recovery_example.pdf');plt.close(fig)
