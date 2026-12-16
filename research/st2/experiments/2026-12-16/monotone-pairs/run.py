"""Train-only isotonic pair response corrections; held-out individual panels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent.parent/"2026-12-15"/"reproduce"))
from common import *
from sklearn.isotonic import IsotonicRegression
K=KEYS['st2']; O=Path('st2mono')
anchor=pd.read_csv('ST2_Development_Calibration_Coherence_Experimentale_0.69215.zip').rename(columns={'p_positive':'anchor'})
oof=pd.read_csv('st2dec15pm/panel_temperature_oof.csv.gz').drop(columns='anchor').rename(columns={'combined|0.16|0.0':'anchor'})
title=pd.read_csv('ST2_Development_Correction_Titres_Experimentale_0.69175.zip').rename(columns={'p_positive':'title'})
def run(fit,s,f=None):
 assert not set(fit.painting)&set(s.targets.painting)
 w=fit[['painting','language','p_positive']]
 a=w.merge(w,on='painting',suffixes=('_x','_y')).query('language_x!=language_y')
 t=s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO)
 t=t.copy()
 prior=fit.groupby('language').p_positive.mean()
 a['center']=a.p_positive_x-a.language_x.map(prior)
 g={}
 for k,u in a.groupby('language_y'):
  g[k]=IsotonicRegression(y_min=.03,y_max=.97,out_of_bounds='clip').fit(u.center,u.p_positive_y)
 t['r']=0.;t['pred']=0.;t['base']=0.
 for (x,y),d in t.groupby(['source_language','target_language']):
  h=a.loc[a.language_x.eq(x)&a.language_y.eq(y)]
  v=d.source_p_positive.to_numpy()-prior[x]
  p=g[y].predict(v)
  if len(h)>=12:
   p1=IsotonicRegression(y_min=.03,y_max=.97,out_of_bounds='clip').fit(h.center,h.p_positive_y).predict(v)
   t.loc[d.index,'r']=(lg(p1)-lg(p))*len(h)/(len(h)+80)
  t.loc[d.index,'pred']=p
  t.loc[d.index,'base']=prior[y]
 t['r']=t.groupby(TARGET).r.transform('mean')
 t['pred']=t.groupby(TARGET).pred.transform('mean')
 if f is None:
  b=allg.query("split=='val'").rename(columns={'language':'target_language'})
  t=t.merge(b[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one').merge(title,on=K,validate='one_to_one')
  assert len(t)==2320 and t.painting.nunique()==83
 else:
  t=t.merge(oof.loc[oof.fold.eq(f)].drop(columns='fold'),on=K+['mask'],validate='one_to_one')
 return t
def candidates(t):
 a=lg(t.anchor)
 return {'anchor':t.anchor,**{f'x{w}':expit(a+w*t.r) for w in (.2,.5,1.)},**{f'm{w}':expit((1-w)*a+w*lg(t.pred)) for w in (.15,.375)}}
sc=simulate(tr,4,815); fits=[]
for f,h in folds.groupby('fold'):
 p=O/f'fold_{f}.json'
 if p.exists(): q=json.loads(p.read_text())
 else:
  hold=set(h.painting); t=run(tr.loc[~tr.painting.isin(hold)],subset(sc,hold),f)
  q={k:score(t,y) for k,y in candidates(t).items()}
  tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(q));tmp.replace(p)
 assert abs(q['anchor']-[.6072527717560723,.6988282381009665,.6334839268421834][f])<1e-9
 fits.append(q);print('fold',f,q,flush=True)
m=pd.DataFrame(fits).mean(); x=m.drop('anchor').idxmin()
print('locked',x,m[x],flush=True)
t=run(tr,dev); p=candidates(t)
d={k:score(t,v) for k,v in [('anchor',p['anchor']),('candidate',p[x]),('title',t.title)]}
assert abs(d['anchor']-.6921529262516751)<1e-9 and abs(d['title']-.6917498652878443)<1e-9
result={'locked_recipe':x,'cv':fits,'cv_mean':m.to_dict(),'development':d,'rows':len(t),'paintings':t.painting.nunique(),'paired_delta_ci95':ci(t,p[x],p['anchor'])}
(O/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(result,flush=True)
