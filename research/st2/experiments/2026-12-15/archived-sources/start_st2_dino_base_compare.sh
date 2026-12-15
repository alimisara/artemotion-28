#!/bin/bash
set -eu
for i in $(seq 1 240); do
  if [ -s st2_dino_rank8_result.json ] && [ -s st2_dino_rank8_oof.csv.gz ] && [ -s dinov2_base_st2_manifest.json ]; then break; fi
  if grep -q Traceback st2_dino_rank8.log st2_dino_base_encode.log; then exit 2; fi
  sleep 2
done
anc=ST2_Development_Reseau_Masque_Poids_Adaptatif_0.69322.zip
score=.6932202408789294
oof=st2_adaptive_gate_oof.csv.gz
check=$(PYTHONPATH=repo python - <<'PY'
from pathlib import Path
import json
r=json.loads(Path('st2_dino_rank8_result.json').read_text())
eligible=[(v,k) for k,v in r['dev'].items() if k!='anchor' and v<r['dev']['anchor']-.0002 and all(x[k]<x['anchor'] for x in r['cv'])]
if eligible: print(min(eligible)[1])
PY
)
if [ -n "$check" ]; then
    packed=$(PYTHONPATH=repo python verify_st2_candidate.py st2_dino_rank8 "$check" DINO_Adapte)
    anc=$(printf '%s' "$packed" | python -c 'import json,sys;print(json.load(sys.stdin)["zip"])')
    score=$(printf '%s' "$packed" | python -c 'import json,sys;print(json.load(sys.stdin)["score"])')
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=repo python - "$check" <<'PY'
import sys,numpy as np,pandas as pd
from scipy.special import logit,expit
from research.data import KEYS
mode,e,w=sys.argv[1].split('|');w=float(w)
d=pd.read_csv('st2_dino_rank8_oof.csv.gz')
log=lambda l:logit(np.clip(l,.01,.99))
a=log(d.anchor);x=log(d[f'adapter-{e}']);z=log(d[f'frozen-{e}'])
p=expit(a+w*(x-z)) if mode=='offset' else expit((1-w)*a+w*x)
d[KEYS['st2']+['mask','fold']].assign(gate_anchor=p).to_csv('st2_dino_rank8_anchor_oof.csv.gz',index=False)
PY
    oof=st2_dino_rank8_anchor_oof.csv.gz
fi
echo "Exact Development anchor: $anc ($score)"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NET_THREADS=3 PYTHONPATH=${ST2_EXTRA_PYTHONPATH:-.}:repo python -u st2_dino_base_compare.py --anchor "$anc" --anchor-score "$score" --oof "$oof"
