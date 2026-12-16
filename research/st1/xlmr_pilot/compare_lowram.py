import sys,numpy as np,pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from scipy.sparse import hstack,csr_matrix
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
n=sys.argv[1]
d=pd.read_csv('dino'+n+'.csv')
assert d.equals(pd.read_csv('xlm'+n+'.csv')) and (d.split=='train').all()
x=np.load('xlm'+n+'.npy',mmap_mode='r');v=np.load('dino'+n+'.npy',mmap_mode='r')
p=np.unique(d.painting); y,labels=pd.factorize(d.emotion,sort=True)
Y=np.eye(8)[y];lang=pd.get_dummies(d.language,dtype='f').values
def centered(z,tr):return normalize(z-z[tr].mean(0))
def visual(Z,L,T,w):
 # Fit linear image residual to frozen text logits, using train rows only.
 ix=inv[T];b=L[T];t=Y[T];weight=w[:,None]
 def obj(u):
  W=u.reshape(-1,8);s=b+(Z@W)[ix]
  loss=(weight[:,0]*(logsumexp(s,axis=1)-(s*t).sum(1))).sum()+.5*u@u
  g=np.zeros((len(Z),8));np.add.at(g,ix,weight*(softmax(s,axis=1)-t))
  return loss,(Z.T@g+W).ravel()
 return (Z@minimize(obj,np.zeros(8*Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':80}).x.reshape(-1,8))[inv]
def metric(ix,pred):
 return np.mean([f1_score(y[ix][j],pred[j],labels=np.unique(y[ix][j]),average='macro') for j in d.iloc[ix].groupby('language').indices.values()])
scores=[];oof=pd.DataFrame({'painting':d.painting,'language':d.language,'gold':d.emotion})
for fold,(t,h) in enumerate(KFold(3,shuffle=True,random_state=815).split(p)):
 T=np.where(d.painting.isin(p[t]))[0]; H=np.where(d.painting.isin(p[h]))[0]
 assert not set(d.painting[T])&set(d.painting[H])
 oof.loc[H,'fold']=fold
 print('Fold',fold+1,flush=True)
 X=centered(x,T)
 _,firstrow,inv=np.unique(d.painting,return_index=True,return_inverse=True)
 inv=inv.ravel()
 V=v[firstrow].astype(float)
 z=normalize(V-np.average(V,axis=0,weights=np.bincount(inv[T],minlength=len(V))))
 a=[]
 for analyzer,r in [('word',(1,2)),('char',(2,5))]:
  f=TfidfVectorizer(analyzer=analyzer,ngram_range=r,min_df=2,max_features=100000,dtype=np.float32)
  f.fit(d.caption.iloc[T].fillna(''));a.append(f.transform(d.caption.fillna('')))
 A=normalize(hstack(a,format='csr'),copy=False);del a,f
 w=1/np.sqrt(np.bincount(y[T])[y[T]]);w/=w.mean()
 rng=np.random.default_rng(815+fold);perm=rng.permutation(p[h])
 while (perm==p[h]).any():perm=rng.permutation(p[h])
 idx=d.drop_duplicates('painting').set_index('painting').index
 first=d.drop_duplicates('painting').index.to_numpy()
 shuffled=first[idx.get_indexer(d.painting.iloc[H].map(dict(zip(p[h],perm))))]
 for name in ['TFIDF','XLM-R','Hybrid']:
  import os
  cache=f'resume_{n}_{fold}_{name}.npy'
  print(name,flush=True)
  if os.path.isfile(cache):
   L=np.load(cache)
  else:
   blocks=[A] if name=='TFIDF' else [X] if name=='XLM-R' else [A,X]
   scale=1.
   if name=='Hybrid':
    scale=1/np.sqrt(np.maximum(1e-20,A.multiply(A).sum(1).A1+np.einsum('ij,ij->i',X,X)))[:,None]
   sizes=[b.shape[1] for b in blocks]
   cuts=np.cumsum(sizes)
   D=sum(sizes)+lang.shape[1]+1
   def logits(W):
    parts=np.split(W,cuts)
    out=parts[-1][-1]+.25*lang@parts[-1][:-1]
    for b,B in zip(blocks,parts):
     out+=scale*(b@B.astype('f'))
    return out
   def fun(u):
    W=u.reshape(D,8); L0=logits(W)[T]
    g=np.zeros((len(d),8));g[T]=(softmax(L0,axis=1)-Y[T])*w[:,None]
    J=np.vstack([b.T@(scale*g).astype('f') for b in blocks]+[.25*lang.T@g,g.sum(0)])
    J[:-1]+=W[:-1]/5.
    loss=w@(logsumexp(L0,axis=1)-(L0*Y[T]).sum(1))+.1*np.sum(W[:-1]**2)
    return loss/w.sum(),J.ravel()/w.sum()
   res=minimize(fun,np.zeros(D*8),jac=True,method='L-BFGS-B',options={'maxiter':250,'gtol':1e-5,'maxcor':5,'ftol':1e-9})
   print(res.message,flush=True)
   L=logits(res.x.reshape(D,8));del res,blocks
   np.save(cache+".tmp.npy",L);os.replace(cache+".tmp.npy",cache)
  R=visual(z,L,T,w)
  for suffix,r in [('',0),('+DINO',R[H]),('+shuffled',R[shuffled])]:
   pred=(L[H]+r).argmax(1)
   scores.append((fold,name+suffix,metric(H,pred)))
   oof.loc[H,name+suffix]=labels[pred]
  print(scores[-3:],flush=True)
 del X,A
s=pd.DataFrame(scores,columns=['fold','model','macro_f1']).pivot(index='model',columns='fold',values='macro_f1')
s['mean']=s.mean(axis=1);print(s);s.to_csv('final_scores'+n+'.csv');oof.to_csv('final_oof'+n+'.csv.gz',index=False)
