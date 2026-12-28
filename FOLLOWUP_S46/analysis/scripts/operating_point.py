"""Additional descriptive quantities from the same logs. Use on private archives."""
import sys,io,zipfile,re,json
import pandas as pd
import numpy as np
def windows():
 for path in sys.argv[1:]:
  with zipfile.ZipFile(path) as z:
   for name in z.namelist():
    if not name.endswith('.zip'):continue
    with zipfile.ZipFile(io.BytesIO(z.read(name))) as q:
     for file in q.namelist():
      if not (file.startswith('runs/') and file.split('/')[-2].startswith('v19A_') and file.endswith('/log.txt') and '_fixmatch_' in file): continue
      cfg=json.loads(q.read(file[:-7]+'run_config.json'))['args']
      assert float(cfg['conf_thresh'])==.8
      for it,data in re.findall(r'\[accept\] iter (\d+): ([^\n]+)',q.read(file).decode()):
       if int(it)<=cfg['max_iterations']*.2:continue
       for d,a,p,n in re.findall(r'd(\d+):share=([\d.]+),prec=([\d.na]+),px=(\d+)',data):
        yield file.split('/')[-2].split('_')[1],cfg['seed'],int(it),int(d),int(n),float(a),float(p)
df=pd.DataFrame(windows(),columns=['dataset','seed','iter','domain','eligible','a','q'])
assert not df.duplicated(['dataset','seed','iter','domain']).any()
assert df.q.between(0,1).all() and df.a.between(0,1).all()
rows=[]
for (ds,seed),g in df.groupby(['dataset','seed']):
 n=g.eligible
 a=g.a
 q=g.q
 A=(n*a).sum()
 E=(n*a*(1-q)).sum()
 al=(a-.00005).clip(0,1)
 el=(n*al*(1-(q+.00005).clip(0,1))).sum()
 ru=(n*(1-al)).sum()
 rows.append([ds,seed,100*A/n.sum(),100*(1-E/A),1000*E/n.sum(),1000*(1-A/n.sum()),100*el/(el+ru)])
b=pd.DataFrame(rows,columns=['dataset','seed','coverage_pct','correct_among_accepted_pct','errors_accepted_per_1000_eligible','all_rejected_per_1000_eligible','lower_bound_pct'])
ref=pd.read_csv('d36_retention.csv').query('period=="late"').sort_values(['dataset','seed'])
assert len(b)==12 and np.allclose(b.lower_bound_pct,ref.lower_bound_pct,atol=1e-7,rtol=0)
print(b.round(3).to_string(index=False))
b.to_csv('operating_point.csv',index=False,float_format='%.10g')
