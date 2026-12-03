from pathlib import Path
import json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(O/f'{name}.{ext}',dpi=200,bbox_inches='tight')
 plt.close(fig)
n=json.loads((R/'reports/presentation-detector-2026-10-29/results.json').read_text())['metrics']['40']['methods']
keys=['diffusion_loss','RND','logpZO','state_mlp','action_mlp','action_gru','predictive_gru'];labels=['Diffusion loss','RND','logpZO','State MLP','State + action MLP','Temporal GRU','Predictive GRU']
fig,ax=plt.subplots(figsize=(10,5))
for i,k in enumerate(keys):
 v=n[k];m=v['AUROC'];lo,hi=v['AUROC_95pct'];color='#88949e' if i<3 else '#245876'
 ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',capsize=4,color=color,markersize=7)
 ax.text(.735,i,f'{m:.3f}',va='center',fontsize=12)
ax.axvline(.5,color='#b1b1b1',ls=':',lw=1.5);ax.set_yticks(range(7),labels);ax.invert_yaxis();ax.set_xlim(.40,.77)
ax.set_xlabel('Failure AUROC at 2 seconds with 95% episode-bootstrap interval')
ax.set_title('Early failure prediction on 256 natural test episodes',loc='left',pad=15)
fig.text(.01,-.045,'Predictive minus temporal: +0.0056 [−0.0145, +0.0246]. Training data differ across baseline groups.',fontsize=11)
fig.tight_layout();save(fig,'early_failure_prediction')
# Prescribed geometry, not a learned or measured performance curve.
fig,ax=plt.subplots(figsize=(9,4.4));j=np.arange(1,9)
for z,col in zip([-1,-.5,0,.5,1],['#284a85','#7b9ac5','#333333','#dcaa6a','#a85e1a']):
 ax.plot(j,10*z*np.sin(np.pi*j/9)**2,'o-',label=f'z = {z:g}',color=col,lw=2)
ax.set_xticks(j);ax.set_ylim(-11,11);ax.set_xlabel('Command within the 8-step chunk');ax.set_ylabel('Added world-x displacement (mm)')
ax.set_title('Five values on one continuous correction map',loc='left',pad=15);ax.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,-.20),frameon=False);ax.axhline(0,color='#bbbbbb',lw=.7,zorder=-1)
fig.tight_layout();save(fig,'correction_family')
v=json.loads((R/'reports/paired-supervision-2026-10-29/cluster-evaluation/results.json').read_text())
keys=['F','N','B','P','uniform_expected','always_minus_full','development_constant','split_half_simulator','realized_hindsight']
labels=['Frozen detector (F)','Nominal-label adaptation (N)','Branch BCE (B)','BCE + paired loss (P)','Uniform random expectation','Always full negative x','Development constant: nominal','Split-half simulator selection','Realized hindsight']
fig,ax=plt.subplots(figsize=(11,6.3))
for i,k in enumerate(keys):
 c=v['methods'][k]['versus_nominal'];m=100*c['difference'];lo,hi=np.array(c['interval_95'])*100
 col='#a85e1a' if i>=7 else '#245876' if i in [2,3] else '#88949e'
 ax.errorbar(m,i,xerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt='s' if i>=7 else 'o',capsize=4,color=col,markersize=7)
ax.axvline(0,color='#555555',ls=':',lw=1.5);ax.set_yticks(range(len(keys)),labels);ax.invert_yaxis();ax.set_xlim(-12,32)
ax.set_xlabel('Success difference from nominal (percentage points), paired 95% interval')
ax.set_title('Paired supervision pilot: 64 test states, eight futures each',loc='left',pad=15)
fig.text(.01,-.025,'P and B choose identically on all test states. Orange controls use simulator outcomes; hindsight reuses evaluation outcomes.',fontsize=10.5)
fig.tight_layout();save(fig,'paired_supervision_comparison')
for src,name in [('reports/presentation-detector-2026-10-29/demo/can-branching-demo.png','can_branching_illustration.png'),('reports/presentation-action-utility-2026-10-29/action-comparison.png','exploratory_policy_samples.png'),('reports/presentation-action-utility-2026-10-29/action-comparison.pdf','exploratory_policy_samples.pdf')]:shutil.copy2(R/src,O/name)
print('Presentation figures created from verified existing results. No experiments run.')
