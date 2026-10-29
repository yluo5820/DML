"""Render the saved critic diagnostic without refitting any models."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('report_directory',type=Path)
    args=parser.parse_args()
    data=json.loads((args.report_directory/'diagnostics.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5))
    ax=axes[0]
    curves=data['development_learning_curves']['full_pairwise']
    steps=np.array([r['step'] for r in next(iter(curves.values()))])[1:]
    for split,color,label in [('train','#20705b','Training states'),('validation','#b45e24','Validation states')]:
        values=100*np.array([[r[split]['pair_accuracy'] for r in rows][1:] for rows in curves.values()])
        ax.plot(steps,values.mean(0),color=color,marker='o',markersize=4,label=label)
        ax.fill_between(steps,values.min(0),values.max(0),color=color,alpha=.14)
    ax.axhline(50,color='#777777',ls=':',lw=1)
    ax.set_xscale('log');ax.set_xticks([25,100,400,2000],['25','100','400','2,000'])
    ax.set_ylim(40,104);ax.set_ylabel('Correctly ordered informative action pairs (%)')
    ax.set_xlabel('Training updates')
    ax.set_title('Local learning curves: pairwise objective',loc='left',fontweight='bold',pad=14)
    ax.legend(frameon=False,loc='center right');ax.grid(axis='y',alpha=.15)
    ax.text(0,-.23,'Mean of 3 initializations; shaded range is not a confidence interval.',
            transform=ax.transAxes,fontsize=8,color='#555555')
    ax=axes[1]
    labels=['Training\n121 informative states','Validation\n31 informative states','Fresh test\n52 informative states']
    splits=['train','validation','test_descriptive_only']
    for offset,method,color,label in [(-.18,'bce','#5a7184','BCE only'),(.18,'pairwise','#a84b4b','BCE + pairwise')]:
        values=[100*data['frozen_diagnostics'][s][method]['ensemble']['pair_accuracy'] for s in splits]
        bars=ax.bar(np.arange(3)+offset,values,width=.33,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1f}' for v in values],padding=3,fontsize=9)
    ax.axhline(50,color='#777777',ls=':',lw=1)
    ax.set_xticks(np.arange(3),labels,fontsize=8)
    ax.set_ylim(0,114);ax.set_ylabel('Correctly ordered informative action pairs (%)')
    ax.set_title('Original frozen three-model ensembles',loc='left',fontweight='bold',pad=14)
    ax.legend(frameon=False,loc='upper right',fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax.text(0,-.23,'Test results are descriptive; no new checkpoint or gate was selected.',
            transform=ax.transAxes,fontsize=8,color='#555555')
    fig.subplots_adjust(left=.065,right=.985,bottom=.23,top=.88,wspace=.28)
    for ext in ['png','svg']:
        fig.savefig(args.report_directory/f'learning-and-generalization.{ext}',dpi=180,facecolor='white')
    svg=args.report_directory/'learning-and-generalization.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')


if __name__=='__main__': main()
