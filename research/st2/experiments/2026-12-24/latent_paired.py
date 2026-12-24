"""Rescore actual prediction archives and compute paired painting bootstrap."""
import argparse,json
import numpy as np
import pandas as pd
from dot_cv import K,load_phase,votes,validate_zip,st2_scores
from research.metrics import vote_log_loss

def main(args):
    phase=load_phase('.','st2')
    assert len(phase)==2320 and phase.painting.nunique()==83 and phase.target_language.nunique()==21
    gold=votes('val')[['painting','language','k','n']].rename(columns={'language':'target_language'})
    d=phase.merge(gold,validate='many_to_one')
    result={}
    for name,path in [('reference',args.reference),('candidate',args.candidate)]:
        validate_zip(path,'st2',phase)
        p=pd.read_csv(path)
        d=d.merge(p.rename(columns={'p_positive':name}),on=K,validate='one_to_one')
        assert len(d)==2320
        s=st2_scores(d.rename(columns={name:'p_positive'}))
        result[name]={k:float(v) for k,v in s.items() if np.isscalar(v)}
    assert abs(result['reference']['log_loss']-.6877389002897155)<1e-10
    d['difference']=vote_log_loss(d.k,d.n,d.candidate)-vote_log_loss(d.k,d.n,d.reference)
    d['w']=1/d.groupby(['source_language','target_language']).painting.transform('size')/d.groupby('target_language').source_language.transform('nunique')/d.target_language.nunique()
    assert abs(d.w.sum()-1)<1e-10
    d['weighted_delta']=d.w*d.difference
    delta=d.weighted_delta.sum()
    assert abs(delta-(result['candidate']['log_loss']-result['reference']['log_loss']))<1e-10
    sums=d.groupby('painting').weighted_delta.sum().to_numpy()
    rng=np.random.default_rng(24)
    boot=sums[rng.integers(0,len(sums),size=(20000,len(sums)))].sum(1)
    result['paired_delta']=float(delta)
    result['fixed_weight_painting_bootstrap_95']=np.quantile(boot,[.025,.975]).tolist()
    result['targets_improved']=int((d.groupby('target_language').weighted_delta.sum()<0).sum())
    result['support']={'triples':len(d),'paintings':int(d.painting.nunique()),'targets':int(d.target_language.nunique())}
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True)
    p.add_argument('--candidate',required=True)
    main(p.parse_args())
