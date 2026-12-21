"""Condition calibration of the ST2 incumbent on estimated pair reliability."""
import json
import numpy as np
from scipy.special import expit
from dot_cv import T, learn, prepare, votes
from refine import adjust
from panel_reliability import learning, loss

def inputs(rows, x, spec):
    _, pairs, _, default_weight = spec
    keys=T+['source_language']
    q=rows[keys].drop_duplicates().join(pairs[['weight']],on=['source_language','target_language'])
    q['u']=np.log(q.weight.fillna(default_weight)/default_weight).clip(-1.,1.)
    a=q.groupby(T).u.agg(['mean','min'])
    u=rows[T].join(a,on=T)[['mean','min']].to_numpy(dtype=float)
    margin=(x.scale-x.prior-.8).to_numpy().clip(-3,3)
    surprise=np.tanh(x.surprise.to_numpy())
    anchor=adjust(x.scale.to_numpy(),.5,1,.5)+.2*surprise*x.prior.to_numpy()
    base=np.column_stack([x.dispersion, x['count'], x.dispersion*margin, x['count']*margin])
    extra=np.column_stack([u, u*margin[:,None], u*surprise[:,None]])
    return anchor,np.column_stack([base,extra])

def run():
    d=prepare()
    v=votes('train')
    f=d.fold.to_numpy()
    Y=(d.k/d.n).to_numpy()
    w=d.w.to_numpy()
    # For each outer split, estimate reliability from paintings appearing only
    # in the two training folds; this mapping never uses outer target labels.
    stats=[]
    for k in sorted(np.unique(f)):
        tr=f!=k
        te=~tr
        outer_fit=v[~v.painting.isin(d.loc[te,'painting'])]
        assert set(outer_fit.painting).isdisjoint(d.loc[te,'painting'])
        # For fitting the calibration coefficients, also cross-fit source-pair
        # reliability within the outer training paintings.
        B=np.empty((len(d),10))
        z=np.empty(len(d))
        for m in [te]+[f==j for j in np.unique(f[tr])]:
            fit=outer_fit[~outer_fit.painting.isin(d.loc[m,'painting'])]
            x=d.loc[m].filter(regex='^f_').rename(columns=lambda s:s[2:])
            z[m],B[m]=inputs(d.loc[m],x,learning(fit))
        nuisance=B[:,:4].copy()
        # Remove components explainable by simple source counts/disagreement,
        # using only the calibration fitting rows and their scorer weights.
        A=np.column_stack([np.ones(len(d)),nuisance])
        P=np.linalg.solve(A[tr].T@(w[tr,None]*A[tr])+1e-8*np.eye(A.shape[1]),
                          A[tr].T@(w[tr,None]*B[tr,4:]))
        X=B[:,4:]-A@P
        # Fixed shrinkage, no tuning or intercept. Test the incremental
        # correction alone, without refitting the incumbent or adding base terms.
        coef=learn(X[tr],z[tr],Y[tr],w[tr],.1)
        base=loss(d.loc[te],expit(z[te]).clip(.01,.99))
        new=loss(d.loc[te],expit(z[te]+X[te]@coef).clip(.01,.99))
        stats.append({'fold':int(k),'anchor':base,'candidate':new,'delta':new-base})
    np.testing.assert_allclose(np.mean([r['anchor'] for r in stats]),.6456085250591584,atol=1e-10,rtol=0.)
    return {'folds':stats,'ridge':.1,'passed':all(r['delta']<0 for r in stats)}

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
