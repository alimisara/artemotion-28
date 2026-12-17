"""Check unambiguous official ST1 Development real/decoy pairs after inference."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from research.data import emotion_rows, load_annotations, load_phase
from research.metrics import st1_decoy_check, st1_scores
from research.submission import validate_zip


def audit(root: Path, predictions: Path) -> dict:
    dev = emotion_rows(load_annotations(root)).query("split == 'val'").copy()
    phase = load_phase(root, "st1", "dev")
    validate_zip(predictions, "st1", phase)
    with ZipFile(predictions) as zipf:
        file = {name: pd.read_csv(zipf.open(name), keep_default_na=False)
                for name in zipf.namelist()}
    paircols=['language','caption']; cols=paircols+['image']
    x=dev.rename(columns={'image_name':'image'})
    x=x[~x.duplicated(paircols,keep=False)].copy()
    P=phase.merge(phase.groupby(paircols).size().rename('n').reset_index(),on=paircols)
    P=P[P.n.eq(2)].drop(columns='n')
    P=P.merge(x[paircols+['image','emotion','painting']].rename(columns={'image':'im_real'}),on=paircols,how='inner')
    P['is_real']=P.image.eq(P.im_real)
    eligible=P.groupby(paircols).is_real.transform('sum').eq(1)
    P=P[eligible]
    for mode,pred in file.items():
        P=P.merge(pred.rename(columns={'label':'text' if 'text' in mode else 'multimodal'}),on='id')
    r,d=[P[P.is_real.eq(i)].sort_values(paircols) for i in (True,False)]
    assert len(r)==len(d)
    assert np.array_equal(r[paircols].to_numpy(),d[paircols].to_numpy())
    assert np.array_equal(r.text.to_numpy(),d.text.to_numpy())
    def macro(df,labels):
        return st1_scores(df.assign(label=labels))['macro']['macro_f1']
    m=dict(n_pairs=len(r),total_dev=len(dev),languages=r.language.nunique(),multimodal_real=macro(r,r.multimodal),
           multimodal_decoy=macro(d,d.multimodal),text=macro(r,r.text),test=st1_decoy_check(r.emotion,r.multimodal,d.multimodal))
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--zip", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.zip), indent=2))


if __name__ == "__main__":
    main()
