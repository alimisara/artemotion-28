"""Apply the fixed ST2 vote-coherence calibration to a supplied reference ZIP."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit,logit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official-repo',type=Path,required=True)
    p.add_argument('--phase-input',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.official_repo.resolve()))
    from research.data import KEYS
    from research.st2.model import SCENARIO,from_phase
    from research.submission import validate_zip,write_submission
    keys=KEYS['st2']
    phase=pd.read_csv(a.phase_input)
    validate_zip(a.reference,'st2',phase)
    ref=pd.read_csv(a.reference).rename(columns={'p_positive':'anchor'})
    g=pd.read_csv(a.official_repo/'tables/multilingual/dataset_eligible_group_votes.csv')
    g=g.loc[g.split.eq('train'),['painting','language','k','n']]
    assert set(g.painting).isdisjoint(phase.painting)
    c=g.groupby('language')[['k','n']].sum()
    prior=(c.k+3.5)/(c.n+5.)
    s=from_phase(phase)
    u=s.sources.copy()
    u['debiased']=u.source_p_positive-u.source_language.map(prior)
    ag=u.groupby(SCENARIO).debiased.agg(['size','std'])
    support=(ag['size']-4.75).clip(-3.5,3.5)/3.5
    coherence=(.19-ag['std'].fillna(.19)).clip(-.19,.19)/.19
    d=s.triples.merge(ag.assign(weight=.08*(support+coherence))[['weight']].reset_index(),on=SCENARIO,validate='many_to_one').merge(ref,on=keys,validate='one_to_one')
    prior_logit=logit(d.target_language.map(prior).clip(.01,.99))
    a0=logit(d.anchor.clip(.01,.99))
    q=expit(a0+d.weight*(a0-prior_logit))
    assert len(q)==len(phase) and np.isfinite(q).all()
    assert a.reference.resolve()!=a.output.resolve()
    write_submission(a.output,'st2',phase,{'predictions.csv':d[keys].assign(p_positive=q)})
    validate_zip(a.output,'st2',phase)
if __name__=='__main__':main()
