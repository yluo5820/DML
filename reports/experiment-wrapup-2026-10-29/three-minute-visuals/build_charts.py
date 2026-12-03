from pathlib import Path
import json,shutil,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/dml-presentation-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[3];O=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':17,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
def plot(labels,values,colors,title,subtitle,foot,name):
 fig,ax=plt.subplots(figsize=(12.8,7.2));fig.subplots_adjust(left=.10,right=.98,top=.78,bottom=.26)
 bars=ax.bar(range(len(values)),values,width=.57,color=colors,zorder=3)
 ax.set_ylabel('Success rate',fontsize=16,labelpad=12);ax.set_ylim(0,100);ax.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%']);ax.tick_params(length=0,pad=10);ax.set_xticks(range(len(labels)),labels,fontsize=15);ax.grid(axis='y',color='#e4e8ec',zorder=0)
 for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,v+3,f'{v:.1f}%',ha='center',va='bottom',fontsize=23,fontweight='bold',color='#203344')
 fig.text(.10,.925,title,fontsize=26,fontweight='bold',color='#203344');fig.text(.10,.867,subtitle,fontsize=16,color='#52616f');fig.text(.10,.08,foot,fontsize=14,color='#33495b',linespacing=1.6)
 for ext in ['png','pdf']:fig.savefig(O/f'{name}.{ext}',dpi=150,facecolor='white')
 plt.close(fig)
a=json.loads((R/'reports/presentation-action-utility-2026-10-29/results.json').read_text())
plot(['Original policy','Random choice\n(expected)','Learned score'],[100*a['controls']['nominal']['success_rate'],100*a['controls']['uniform_random_expected']['success_rate'],100*a['primary']['success_rate']],['#95a0aa','#c4cbd1','#246782'],'Selecting among policy samples','Exploratory pilot: 256 fresh states, three candidate action chunks','Learned score versus original: +5.9 percentage points (95% interval +0.4 to +11.3).\nOne measured future per candidate. Result applies to this sampled candidate bank.','slide2_policy_sampling')
b=json.loads((R/'reports/paired-supervision-2026-10-29/cluster-evaluation/results.json').read_text())
plot(['Original\npolicy','Standard\ntraining','Added action-\ndifference loss','Extra simulator\nrollouts*'],[100*b['methods'][k]['success_rate'] for k in ['nominal','B','P','split_half_simulator']],['#95a0aa','#246782','#246782','#b96d28'],'Structured correction experiment','Separate cohort: 64 fresh states, five corrections, eight futures per correction','Both trained selectors made identical choices on all 64 states.\n*Simulation diagnostic: +11.5 points (95% interval +5.7 to +18.0), using extra test-state rollouts.','slide4_correction_results')
shutil.copy2(R/'reports/presentation-detector-2026-10-29/demo/can-branching-demo.png',O/'slide1_actual_simulation.png')
print('Created two scientific result charts and copied the actual simulation illustration.')
