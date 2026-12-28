"""Export the prespecified rows, descriptive counts and observed paired effects.
Run in this directory after verify_d36.py. No input images are used.
"""
import numpy as np
import pandas as pd
from scipy.stats import t
c=pd.read_csv('d36_contrasts.csv')
r=pd.read_csv('d36_runs.csv')
order=['prostate','fundus','MNMS','BUSI']
labels=['Prostate','Fundus','M&Ms','BUSI']
rules=['selected','final','swad_class_log']
c=c[c.rule.isin(rules)&(c.contrast!='oracle-ungated')].copy()
assert len(c)==24
c['registered_rule_met']=(c.delta.abs()>=.5)&(c.p<.05)
c['se']=c[['seed42','seed1337','seed2024']].std(axis=1,ddof=1)/np.sqrt(3)
c['lo90']=c.delta-t.ppf(.95,2)*c.se
c['hi90']=c.delta+t.ppf(.95,2)*c.se
c['equivalent']=c.p_tost<.05
assert (c.equivalent==((c.lo90>-.5)&(c.hi90<.5))).all()
def export(df,name):df.to_csv(name,index=False,float_format='%.9g')
export(c.drop(columns=['corner_min_p','corner_max_p','se','mde80']),'registered_24.csv')
s=c[(c.contrast=='daep-T0.80')&(c.rule=='selected')].set_index('dataset').loc[order].copy()
assert not s.registered_rule_met.any() and not s.equivalent.any()
a=r[r.arm=='A'].groupby(['dataset','mode']).selected.agg(['mean','std']).unstack()
for arm in ['daep','T0.80']:
 for f in ['mean','std']: s[arm+'_'+f]=a[f,arm]
assert np.allclose(s.daep_mean-s['T0.80_mean'],s.delta)
s['benchmark']=labels
export(s[['benchmark','daep_mean','daep_std','T0.80_mean','T0.80_std','delta','lo95','hi95','p','holm','p_tost','lo90','hi90']],'main_table.csv')
print(pd.read_csv('main_table.csv').round(3).to_string(index=False))
q=pd.read_csv('d36_retention.csv').query('period=="late"')
assert len(q)==12 and q.lower_bound_pct.min()>82
f=q.groupby('dataset').lower_bound_pct.min().loc[order]
floor=np.floor(f*10)/10
assert floor.tolist()==[91.7,89.0,90.5,82.1]
export(pd.DataFrame(dict(benchmark=labels,min_retained_pct=floor.values,max_rejected_pct=100-floor.values)),'retention_summary.csv')
