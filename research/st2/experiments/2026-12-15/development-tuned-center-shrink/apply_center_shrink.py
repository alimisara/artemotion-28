"""Apply a Development-tuned ST2 center shrink. This is not a held-out benchmark result."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit

def center_shrink(p):
    p=np.asarray(p,dtype=float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid probability in reference")
    z=logit(np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps))
    return np.clip(expit(1.05*(z-.8*(z-.1)*np.exp(-np.power(z/1.05,8)))),.01,.99)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official-repo',type=Path,required=True)
    p.add_argument('--phase-input',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True,help='Title-correction Development ZIP used as the reference')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.official_repo.resolve()))
    from research.data import KEYS
    from research.submission import validate_zip,write_submission
    if a.reference.resolve()==a.output.resolve():
        p.error('output must not replace reference')
    phase=pd.read_csv(a.phase_input)
    validate_zip(a.reference,'st2',phase)
    keys=KEYS['st2']
    ref=pd.read_csv(a.reference)
    pred=phase[keys].merge(ref[keys+['p_positive']],on=keys,validate='one_to_one')
    if len(pred)!=len(phase):
        raise ValueError("Reference must cover every official input key")
    pred['p_positive']=center_shrink(pred.p_positive)
    write_submission(a.output,'st2',phase,{'predictions.csv':pred})
    validate_zip(a.output,'st2',phase)
if __name__=='__main__':main()
