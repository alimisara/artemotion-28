"""Train-only visually conditioned isotonic pair response corrections; held-out individual panels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent.parent/"2026-12-15"/"reproduce"))
from common import *
from sklearn.isotonic import IsotonicRegression
K=KEYS['st2']; O=Path('st2monovis')
anchor=pd.read_csv('ST2_Development_Calibration_Coherence_Experimentale_0.69215.zip').rename(columns={'p_positive':'anchor'})
oof=pd.read_csv('st2dec15pm/panel_temperature_oof.csv.gz').drop(columns='anchor').rename(columns={'combined|0.16|0.0':'anchor'})
title=pd.read_csv('ST2_Development_Correction_Titres_Experimentale_0.69175.zip').rename(columns={'p_positive':'title'})
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
weak=official_train_counts()
weak=weak.loc[weak.n.between(1,4)&weak.language.isin(lang)].copy()
weak['p_positive']=weak.k/weak.n
ww=[]
for fn in ('dinov2_st2_features.npz','siglip2_frozen_features.npz'):
 z=np.load(fn,allow_pickle=False)
 v=pd.DataFrame(z['features'],index=z['paintings']).reindex(items).to_numpy()
 ok=np.isfinite(v).all(1)
 v=np.nan_to_num(v)
 ww.append((v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8),ok))
def run(fit,s,f=None):
 assert not set(fit.painting)&set(s.targets.painting)
 i=np.array([xi[p] for p in sorted(fit.painting.unique())])
 vectors=[]
 for v,ok in ww:
  p=PCA(n_components=12,whiten=True,svd_solver='randomized',random_state=604).fit(v[i[ok[i]]])
  a=np.zeros((len(v),12));a[ok]=p.transform(v[ok]).clip(-3,3);vectors.append(a)
 X=np.column_stack(vectors)
 cluster=KMeans(n_clusters=5,n_init=4,random_state=341).fit(X[i]).predict(X)
 cmap=dict(zip(items,cluster))
 cols=['painting','language','p_positive']
 a=fit[cols].copy()
 b=a.assign(weight=1.,kind='eligible')
 w=weak.loc[weak.painting.isin(fit.painting)].copy()
 cap=pd.concat([b,w[cols].assign(weight=.35*w.n.to_numpy()/5.,kind='weak')])
 t=(s.triples if len(s.triples) else s.sources.merge(s.targets,on=SCENARIO)).copy()
 t['cluster']=t.painting.map(cmap)
 prior=fit.groupby('language').p_positive.mean()
 for name,c in [('eligible',b),('r',cap)]:
  d=a.merge(c,on='painting',suffixes=('_x','_y')).query('language_x!=language_y')
  d['cluster']=d.painting.map(cmap)
  d['center']=d.p_positive_x-d.language_x.map(prior)
  gr=d.groupby(['language_x','language_y']); ds=d.groupby(['language_x','language_y','cluster'])
  t[name]=0.
  for (x,y,j),v in t.groupby(['source_language','target_language','cluster']):
   if (x,y,j) not in ds.groups or (x,y) not in gr.groups: continue
   h=ds.get_group((x,y,j)); n=h.weight.sum()
   if n<17: continue
   g=gr.get_group((x,y)); test=v.source_p_positive.to_numpy()-prior[x]
   def iso(q):return IsotonicRegression(y_min=.03,y_max=.97,out_of_bounds='clip').fit(q.center,q.p_positive_y,sample_weight=q.weight).predict(test)
   t.loc[v.index,name]=(lg(iso(h))-lg(iso(g)))*n/(n+70)
  t[name]=t.groupby(TARGET)[name].transform('mean')
 if f is None:
  gold=allg.query("split=='val'").rename(columns={'language':'target_language'})
  t=t.merge(gold[['painting','target_language','k','n']],on=['painting','target_language'],validate='many_to_one').merge(anchor,on=K,validate='one_to_one').merge(title,on=K,validate='one_to_one')
  assert len(t)==2320 and t.painting.nunique()==83
 else:t=t.merge(oof.loc[oof.fold.eq(f)].drop(columns='fold'),on=K+['mask'],validate='one_to_one')
 return t
def candidates(t):
 a=lg(t.anchor)
 return {'anchor':t.anchor,**{f'x{w}':expit(a+w*t.r) for w in (.2,.5,1.)},**{f'eligible{w}':expit(a+w*t.eligible) for w in (.2,.5,1.)}}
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
