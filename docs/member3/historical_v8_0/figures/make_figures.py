"""Regenerate figures from figure_data.csv; data copied from V8.0 frozen outputs."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#20354D','axes.edgecolor':'#9DADB8','xtick.color':'#384A58','ytick.color':'#384A58'})
navy='#20354D'; teal='#008879'; blue='#2E648B'; gray='#E2EAF0'; orange='#B76537'
def save(fig,name):
 fig.savefig(P/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.13,facecolor='white');fig.savefig(P/(name+'.svg'),bbox_inches='tight',pad_inches=.13,facecolor='white');plt.close(fig)
# English labels for both language versions, editable SVG text.
fig,ax=plt.subplots(figsize=(11,5.1)); ax.set_xlim(0,11);ax.set_ylim(0,5.1);ax.axis('off')
def box(x,y,w,h,title,sub,fc):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=.09',fc=fc,ec='#C7D6DE',lw=.9));ax.text(x+w/2,y+h*.66,title,ha='center',va='center',fontsize=10,fontweight='bold',color=navy);ax.text(x+w/2,y+h*.28,sub,ha='center',va='center',fontsize=10,color=navy)
def arrow(x,y,x2,y2):ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle='-|>',mutation_scale=13,color='#718998',lw=1.3))
ax.text(.2,4.85,'Original CRL',fontsize=13,fontweight='bold',color=blue)
for x,t,s in [(.25,'Image & text features','I, T'),(3.0,'Full projection',r'$R=IT^\top$'),(5.75,'Normalization','Task-specific'),(8.5,'Downstream task','Clustering / few-shot')]:box(x,3.79,2.24,.78,t,s,'#EDF3F7')
for x in [2.54,5.29,8.04]:arrow(x,4.18,x+.41,4.18)
ax.plot([.2,10.8],[3.54,3.54],color='#CAD7DE',lw=1)
ax.text(.2,3.26,'V8.0 calibration (unlabeled)',fontsize=13,fontweight='bold',color=teal)
for x,t,s in [(.25,'Calibration responses',r'$F=I_cT^\top$'),(3.0,'Anchored directions',r'$P=[a,QU]$'),(5.75,'Adaptive rank',r'Residual energy $\geq$ 97%'),(8.5,'Compact text bases',r"$T'=P_k^\top T$")]:box(x,2.21,2.24,.78,t,s,'#E6F4F1')
for x in [2.54,5.29,8.04]:arrow(x,2.60,x+.41,2.60)
ax.text(.2,1.82,'V8.0 inference',fontsize=13,fontweight='bold',color=teal)
for x,t,s in [(.25,'Compact projection',r"$Y=IT'^\top$"),(3.0,'Normalization','Task-specific'),(5.75,'Partial whitening',r'$\alpha=0.25$'),(8.5,'Downstream task','Clustering / few-shot')]:box(x,.76,2.24,.78,t,s,'#E6F4F1')
for x in [2.54,5.29,8.04]:arrow(x,1.15,x+.41,1.15)
ax.text(.25,.36,'Fit and store the compact bases and task-specific spectral operators; no label input to calibration.',fontsize=10,color='#526675')
save(fig,'fig1_workflow')
rows=list(csv.DictReader((P/'figure_data.csv').open()));labels=[r['criterion'].title() for r in rows];m=np.array([int(r['M']) for r in rows]);k=np.array([int(r['k']) for r in rows]);retain=k/m*100
fig,ax=plt.subplots(figsize=(8.3,4.5));y=np.arange(len(rows));ax.barh(y,100,color=gray,height=.57,label='Removed');ax.barh(y,retain,color=teal,height=.57,label='Retained');ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,135);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Share of original response dimensions (%)');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
for i,(a,b,rr) in enumerate(zip(m,k,retain)):ax.text(102,i,f'{a} → {b}',va='center',fontsize=10,color=navy);ax.text(max(rr/2,4),i,f'{rr:.1f}%',va='center',ha='center',fontsize=10,color='white',fontweight='bold')
ax.legend(loc='lower right',bbox_to_anchor=(1,.99),ncol=2,frameon=False);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0);fig.tight_layout();save(fig,'fig2_dimensions')
fig,ax=plt.subplots(figsize=(8.4,4.5));x=np.arange(len(rows));nmi=np.array([float(r['delta_nmi_pp']) for r in rows]);few=np.array([float(r['delta_fewshot_pp']) for r in rows]);width=.34
ax.bar(x-width/2,nmi,width,color=blue,label='NMI');ax.bar(x+width/2,few,width,color=teal,label='Few-shot accuracy');ax.axhline(0,color='#435767',lw=.9);ax.axvline(3.5,color='#A9B8C2',ls='--',lw=1);ax.set_xticks(x,labels);ax.set_ylabel('Change vs matched_full (pp)');ax.set_ylim(-1.3,13.3);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.legend(loc='lower left',bbox_to_anchor=(0,1.015),frameon=False,ncol=2)
for xs,vs in [(x-width/2,nmi),(x+width/2,few)]:
 for xx,v in zip(xs,vs):ax.text(xx,v+(.17 if v>=0 else -.16),f'{v:+.2f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=9,color=navy)
ax.text(1.5,12.65,'CLEVR4',ha='center',color='#657583',fontsize=10);ax.text(4.5,12.65,'Cards',ha='center',color='#657583',fontsize=10);fig.tight_layout();save(fig,'fig3_performance')
