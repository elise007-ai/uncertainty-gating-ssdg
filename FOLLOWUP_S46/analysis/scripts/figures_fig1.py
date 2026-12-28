"""Figure 1 of the ERX article (paired Dice differences). Run in a folder holding registered_24.csv
(FOLLOWUP_S46/analysis/table_inputs); writes figures/Fig1_gate_comparison.pdf/.png. bounds() and diagnostic() draw
figures of an earlier draft and are kept as a record only."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from pathlib import Path
out=Path('figures')
out.mkdir(exist_ok=True)
ink='#152e45'
blue='#006c77'
gold='#ae4a13'
grey='#57677a'
pale='#eff4f7'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.6,'axes.labelcolor':ink,'text.color':ink,
 'xtick.color':grey,'ytick.color':ink,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':'#b6c5cc','ytick.major.size':0,'xtick.major.size':3})
order=['prostate','fundus','MNMS','BUSI']
names=['Prostate','Fundus','M&Ms','BUSI']
def save(f,n):
 f.savefig(out/(n+'.pdf'),metadata={'CreationDate':None})
 f.savefig(out/(n+'.png'),dpi=300)
 plt.close(f)
def header(a,x,s):
 a.text(x,1.025,s,transform=a.transAxes,va='bottom',ha='left',weight='bold',fontsize=9.6)
def base(a,lim,ticks,pts):
 a.set_xlim(*lim)
 a.set_xticks(ticks)
 a.set_yticks(pts,labels=names)
 a.set_axisbelow(True)
 a.grid(axis='x',color='#dce5e9',lw=.6)
 for j,k in enumerate(pts):
  if j%2==0:a.axhspan(k-.49,k+.49,color=pale,zorder=-3)
 a.set_ylim(3.5,-.5)
 a.tick_params(axis='y',pad=7)
def legend(f,ls,loc):
 f.legend(handles=ls,ncol=len(ls),loc='upper left',bbox_to_anchor=loc,frameon=False,
        handlelength=1.5,handletextpad=.45,columnspacing=1.6,fontsize=9.6,borderaxespad=0)
def line(c,m,tag,ls='-',fill=None):
 return Line2D([],[],color=c,marker=m,label=tag,ls=ls,lw=1.35,markersize=5,mfc=fill or c)
def performance():
 df=pd.read_csv('registered_24.csv').query('contrast=="daep-T0.80"')
 f=plt.figure(figsize=(7.05,4.70))
 a=f.add_axes([.146,.148,.52,.68])
 base(a,(-7,8.4),range(-6,9,2),range(4))
 a.axvline(0,color=ink,lw=.9)
 a.set_xlabel('Test Dice difference (percentage points)',labelpad=6)
 ls=[]
 for i,(rule,desc,c,m) in enumerate(zip(['selected','final','swad_class_log'],['Source validation','Final iteration','Fixed-window average'],[blue,gold,grey],['o','s','^'])):
  b=df[df.rule==rule].set_index('dataset').loc[order]
  y=np.arange(4)+.258*(i-1)
  a.errorbar(b.delta,y,xerr=[b.delta-b.lo95,b.hi95-b.delta],fmt=m,color=c,capsize=2.5,markersize=4.9,lw=1.3)
  for yy,(_,v) in zip(y,b.iterrows()):
   a.text(1.028,yy,f'{v.delta:+.2f} [{v.lo95:.2f}, {v.hi95:.2f}]'.replace('-','−'),transform=a.get_yaxis_transform(),color=c,va='center',fontsize=9.6)
  ls.append(line(c,m,desc))
 header(a,0,'DAEP minus confidence threshold')
 header(a,1.028,'Mean [95% CI]')
 legend(f,ls,(.135,.985))
 save(f,'Fig1_gate_comparison')
def bounds():
 q=pd.read_csv('d36_retention.csv').query('period=="late"')
 b=pd.read_csv('retention_summary.csv')
 assert list(b.benchmark)==names
 f=plt.figure(figsize=(7.05,3.47))
 a=f.add_axes([.146,.19,.49,.60])
 base(a,(80,100),range(80,101,5),range(4))
 ls=[]
 for i,(seed,c,m) in enumerate(zip([42,1337,2024],[blue,gold,grey],['o','s','^'])):
  x=q[q.seed==seed].set_index('dataset').loc[order].lower_bound_pct
  a.scatter(x,np.arange(4)+.251*(i-1),s=23,marker=m,color=c,zorder=3)
  ls.append(line(c,m,'Seed '+str(seed),''))
 for j,row in b.iterrows():
  a.text(1.185,j,f'≥ {row.min_retained_pct:.1f}%',transform=a.get_yaxis_transform(),ha='center',va='center',weight='bold',color=blue)
  a.text(1.535,j,f'≤ {row.max_rejected_pct:.1f}%',transform=a.get_yaxis_transform(),ha='center',va='center',weight='bold',color=ink)
 a.set_xlabel('Lower bound on errors retained (%)',labelpad=6)
 header(a,0,'Run-level bounds')
 for x,t in [(1.185,'Retained'),(1.535,'Excluded')]:
  a.text(x,1.025,t,transform=a.transAxes,ha='center',va='bottom',weight='bold')
 legend(f,ls,(.137,.98))
 save(f,'Fig2_error_bounds')
def diagnostic():
 d=pd.read_csv('teacher_diagnostic.csv')
 assert list(d.benchmark)==names
 f=plt.figure(figsize=(7.05,3.45))
 a=f.add_axes([.146,.19,.457,.59])
 b=f.add_axes([.703,.19,.265,.59])
 base(a,(.5,1),np.arange(.5,1.01,.1),range(4))
 base(b,(0,100),[0,50,100],range(4))
 b.tick_params(labelleft=False)
 for j,v in d.iterrows():
  x,y=v.band_auroc,v.whole_auroc
  a.plot([x,y],[j,j],color='#a3b5c1',lw=1.5)
  for k,c,m,delta in [(x,gold,'s',-.052),(y,blue,'o',.052)]:
   a.plot(k,j,marker=m,color=c,ms=5)
   a.text(k+delta,j,f'{k:.2f}',ha='center',va='center',color=c,fontsize=9.6)
  b.barh(j,v.error_share_pct,height=.35,color=ink)
  b.text(v.error_share_pct-3,j,str(int(v.error_share_pct))+'%',ha='right',va='center',color='white',fontsize=9.6)
 a.set_xlabel('Area under the ROC curve',labelpad=6)
 b.set_xlabel('Share of errors (%)',labelpad=6)
 header(a,0,'(a)  Error ranking by vacuity')
 header(b,-.053,'(b)  Errors in band')
 legend(f,[line(blue,'o','All pixels',''),line(gold,'s','Within 5 pixels of the reference boundary','')],(.133,.978))
 save(f,'Fig3_boundary_diagnostic')
if __name__=='__main__':
 performance()
