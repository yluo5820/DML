"""Publication-style static figures for the completed local pilot."""
import json
from pathlib import Path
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
fig,axes=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={'width_ratios':[1.15,1]})
for i,n in enumerate(names):
    row=r['monitoring'][n]; v=row['failure_AUROC']; lo,hi=row['failure_AUROC_episode_bootstrap_95pct']
    axes[0].errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color=color(n),capsize=3)
axes[0].axvline(.5,color='#aaa',ls='--',lw=1)
axes[0].set(yticks=range(len(names)),yticklabels=[label(n) for n in names],xlim=(0,1),xlabel='Failure AUROC · episode bootstrap 95% interval',title=f'Early monitoring at step {r["query_step"]}')
axes[0].invert_yaxis()
d=r['decisions']; ns=list(d['scorers'])
for i,n in enumerate(ns):
    axes[1].barh(i,d['scorers'][n]['selection_success'],color=color(n),height=.6)
    axes[1].text(d['scorers'][n]['selection_success']+.01,i,f"{100*d['scorers'][n]['selection_success']:.1f}%",va='center',fontsize=9)
for key,c,style in [('nominal','#333','--'),('random','#aaa',':'),('hindsight_best','#44805b','-.')]:
    axes[1].axvline(d['baselines'][key],color=c,ls=style,lw=1.5,label=key.replace('_',' ').capitalize())
axes[1].set(yticks=range(len(ns)),yticklabels=[label(n) for n in ns],xlim=(0,1.09),xlabel='Chosen-action rollout success',title=f'{d["n_states"]} states · {d["n_candidates_per_state"]} candidates each')
axes[1].invert_yaxis();axes[1].legend(loc='lower left',fontsize=8)
fig.suptitle('Can grip-friction stress test · preliminary held-out comparison',fontsize=14)
fig.tight_layout();fig.savefig(root/'baseline_comparison.png',dpi=180);fig.savefig(root/'baseline_comparison.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,3.4))
for ax,method in zip(axes,['RND','logpZO']):
    for seed in r['training']['seeds']:
        t=json.loads((Path('runs/can-baselines-b8')/f'{method}-{seed}-trace.json').read_text())
        ax.plot([v['step'] for v in t],[v['validation_loss'] for v in t],label=f'Seed {seed}')
    ax.set(title=method,xlabel='Optimizer updates',ylabel='Successful-episode validation loss',yscale='log');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(root/'training_curves.png',dpi=180);fig.savefig(root/'training_curves.pdf');plt.close(fig)
