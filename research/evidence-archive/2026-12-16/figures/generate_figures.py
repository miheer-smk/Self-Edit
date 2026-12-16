"""Regenerate descriptive figures from the bundled aggregate data only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Patch

HERE=Path(__file__).resolve().parent
D=json.loads((HERE/'figure_data.json').read_text())
NAVY='#19344D'
BLUE='#306D99'
TEAL='#007F78'
ORANGE='#B65D27'
GREY='#8796A5'
LIGHT='#D8E2E9'
INK='#172D3C'
MUTED='#526678'
BG='#FFFFFF'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':INK,'axes.edgecolor':LIGHT,'figure.facecolor':BG,'axes.facecolor':BG,'savefig.facecolor':BG,'axes.titleweight':'bold','axes.titlecolor':INK,'text.color':INK})
def header(fig,title,subtitle):
    fig.text(.06,.953,title,ha='left',va='top',fontsize=19,fontweight='bold',color=NAVY)
    fig.text(.06,.895,subtitle,ha='left',va='top',fontsize=11,color=MUTED)
def finish(fig,name,note):
    fig.text(.06,.03,note,ha='left',va='bottom',fontsize=9,color=MUTED,wrap=True)
    fig.savefig(HERE/name,dpi=180,bbox_inches=None)
    plt.close(fig)
def grid(ax,axis='x'):
    ax.grid(axis=axis,color=LIGHT,linewidth=.8,alpha=.8);ax.set_axisbelow(True)
def counts(ax,bars,values,offset=.6):
    for bar,v in zip(bars,values):
        ax.text(v+offset,bar.get_y()+bar.get_height()/2,f'{v:,}',va='center',fontsize=10,fontweight='bold')

# Fig 1: exact detection and supported repairs
c=D['localization']['cases']
fig,ax=plt.subplots(figsize=(11,6.4));fig.subplots_adjust(left=.27,right=.91,top=.79,bottom=.17)
header(fig,'Reference-assisted localization across 24 layers','Seven predefined injected-fault cases | comparison to evaluator ground truth')
y=np.arange(len(c))
ax.barh(y,[r['expected'] for r in c],height=.67,color=LIGHT,label='Injected / expected')
bars=ax.barh(y,[r['detected'] for r in c],height=.42,color=BLUE,label='Detected')
ax.barh(y,[r['repaired'] for r in c],height=.19,color=TEAL,label='Supported inverse repairs')
ax.set_yticks(y,[r['label'] for r in c]);ax.invert_yaxis();ax.set_xlim(0,55);grid(ax)
for i,r in enumerate(c):
    label=f"{r['detected']}/{r['expected']} • {r['decision'].replace('_',' ').lower()}"
    ax.text(r['detected']+.8,i,label,va='center',fontsize=9.5,color=INK,fontweight='bold')
ax.set_xlabel('Number of neuron columns')
ax.legend(loc='upper left',bbox_to_anchor=(0,1.09),frameon=False,ncol=3,fontsize=9)
finish(fig,'01_reference_assisted_localization.png','65/65 changed sites detected; 64 supported inverse repairs; unsupported sign flip correctly abstained. Null case made no change. Not reference-free natural-fault diagnosis.')

# Fig 2: support size and transaction scores
s=D['support'];t=D['transaction']
fig,(a,b)=plt.subplots(1,2,figsize=(12,6.1),gridspec_kw={'width_ratios':[.9,1.3]})
fig.subplots_adjust(left=.18,right=.95,top=.75,bottom=.19,wspace=.48)
header(fig,'Frozen development candidate and reversible transaction','94.1% support reduction retained selected-panel scores; actual registered weights were restored.')
a.set_title('A  |  Candidate size',loc='left',fontsize=12)
vals=[s['initial'],s['intermediate'],s['frozen']];ys=np.arange(3)
bars=a.barh(ys,vals,color=[GREY,BLUE,TEAL],height=.55)
a.set_yticks(ys,['Initial support','First reduction','Frozen support']);a.invert_yaxis();a.set_xlim(0,11500);grid(a)
counts(a,bars,vals,180);a.set_xlabel('Selected neuron columns')
b.set_title('B  |  Exact temporary weight transaction',loc='left',fontsize=12)
panels=['fit','transfer','preservation'];den=[16,15,16];x=np.arange(3)
for j,(stage,col,label) in enumerate([('baseline',GREY,'Baseline'),('edited',TEAL,'Temporary edit'),('restored',BLUE,'Restored')]):
    values=[t['summary'][stage][k]['strict'] for k in panels]
    bars=b.bar(x+(j-1)*.25,[v/n for v,n in zip(values,den)],width=.23,label=label,color=col)
    for idx,(bar,v,n) in enumerate(zip(bars,values,den)):
        if idx == 2: continue
        b.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.018,f'{v}/{n}',ha='center',fontsize=8.5,fontweight='bold')
b.text(2,1.035,'all 16/16',ha='center',fontsize=9,fontweight='bold')
b.set_xticks(x,['Fit','Transfer','Preservation']);b.set_ylim(0,1.14);b.yaxis.set_major_formatter(PercentFormatter(1));grid(b,'y');b.legend(loc='upper left',bbox_to_anchor=(0,1.16),ncol=3,frameon=False,fontsize=8)
finish(fig,'02_frozen_candidate_transaction.png','All panels were exposed during development. Candidate size is not a minimality or uniqueness result. Exact restoration is of registered state and tested logits, not universal behavior.')

# Fig 3: previous ablations, separate panels and churn
h=D['historical_ablation']
fig,(a,b)=plt.subplots(1,2,figsize=(11,5.7),gridspec_kw={'width_ratios':[1.35,1]});fig.subplots_adjust(left=.09,right=.95,top=.76,bottom=.24,wspace=.52)
header(fig,'Earlier controlled ablations: accuracy can hide churn','Stage 17A and Stage 18B | inherited Paper 1 evidence, distinct experiments')
a.set_title('A  |  Aggregate correctness',loc='left',fontsize=12)
x=np.arange(2)
for j,(k,col,label) in enumerate([('original',GREY,'Original'),('ablated',ORANGE,'Ablated'),('restored',TEAL,'Restored')]):
    vals=[h['stage17a'][k],h['stage18b'][k]]
    bars=a.bar(x+(j-1)*.25,[v/96 for v in vals],width=.23,color=col,label=label)
    for bar,v in zip(bars,vals):
        a.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.018,f'{v}/96',ha='center',fontsize=9,fontweight='bold')
a.set_xticks(x,['Stage 17A','Stage 18B']);a.set_ylim(0,1.12);a.yaxis.set_major_formatter(PercentFormatter(1));grid(a,'y');a.legend(loc='upper center',bbox_to_anchor=(.5,-.14),frameon=False,ncol=3,fontsize=9)
b.set_title('B  |  Stage 18B paired changes',loc='left',fontsize=12)
labels=['Correctness gains','Correctness losses','Prediction changes']
v=[6,6,13];bars=b.barh(np.arange(3),v,color=[TEAL,ORANGE,BLUE],height=.54);b.set_yticks(np.arange(3),labels);b.invert_yaxis();b.set_xlim(0,15);grid(b);counts(b,bars,v,.35);b.set_xlabel('Items')
finish(fig,'03_earlier_ablation_churn.png','Stage 18B: six gains and six losses cancel in total accuracy, while thirteen prediction states change. No aggregate gain is claimed.')

# Fig 4: fixed public-development capability transfer
d=D['transfer']['domains'];fig,ax=plt.subplots(figsize=(11,6.8));fig.subplots_adjust(left=.27,right=.92,top=.79,bottom=.15)
header(fig,'Fixed candidate did not generalize across capability probes','Semantic correctness | 24 items in each of seven public-development domains (168 total)')
y=np.arange(len(d));v0=[r['baseline'] for r in d];v1=[r['edited'] for r in d]
b0=ax.barh(y-.19,v0,height=.34,color=GREY,label='Original')
b1=ax.barh(y+.19,v1,height=.34,color=ORANGE,label='Frozen candidate')
ax.set_yticks(y,[r['label'] for r in d]);ax.invert_yaxis();ax.set_xlim(0,26.5);ax.set_xticks([0,6,12,18,24]);grid(ax);counts(ax,b0,v0,.35);counts(ax,b1,v1,.35);ax.set_xlabel('Semantically correct responses (out of 24)')
ax.legend(loc='upper left',bbox_to_anchor=(0,1.08),frameon=False,ncol=2)
finish(fig,'04_fixed_capability_transfer.png','Overall: 65/168 → 62/168 (1 gain, 4 regressions). Historical anchors: 16/16 unchanged, excluded from totals. Public development, not independent confirmation.')

# Fig 5: mathematical theorem restricted oracle vs fixed
m=D['math']
fig,ax=plt.subplots(figsize=(10.8,4.9));fig.subplots_adjust(left=.31,right=.9,top=.77,bottom=.22)
header(fig,'Finite mathematical benchmark: query requirements','64 × 64 single-active-pair bounded-error oracle | guaranteed residual floor 1/257')
vals=[m['adaptive_upper'],m['fixed_exact']]
ax.barh([0,1],[v-1 for v in vals],left=1,height=.48,color=[TEAL,BLUE]);ax.set_yticks([0,1],['Adaptive: proved sufficient','Fixed plan: proved necessary']);ax.invert_yaxis();ax.set_xscale('log');ax.set_xlim(1,13000);grid(ax)
for i,v in enumerate(vals):ax.text(v*1.13,i,f'{v:,}',va='center',fontsize=13,fontweight='bold')
ax.set_xlabel('Oracle measurements (log scale)')
finish(fig,'05_finite_oracle_query_bound.png','14 is an upper bound for the adaptive strategy, not a proved adaptive optimum; 4,096 is the exact fixed-plan requirement under the stated oracle. No transformer speedup or accuracy claim.')

print('Generated five retrospective figures without model access.')
