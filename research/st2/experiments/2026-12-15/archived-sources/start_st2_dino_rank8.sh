#!/bin/bash
set -eu
for i in $(seq 1 100); do
  if [ -s st2_source_attention_result.json ] && [ -s st2_source_attention_oof.csv.gz ] && [ -s st2_dino_qkv_cache.npz ]; then break; fi
  if grep -q Traceback st2_source_attention.log st2_dino_qkv_cache.log; then exit 2; fi
  sleep 2
done
settings=$(PYTHONPATH=repo python - <<'PY'
from pathlib import Path
import json
s=json.loads(Path('st2_source_attention_result.json').read_text())
scores=[(v,k) for k,v in s['dev'].items() if k!='anchor' and v<s['dev']['anchor']-.0002 and all(x[k]<x['anchor'] for x in s['cv'])]
if scores:
 v,k=min(scores)
 print(k)
PY
)
anc=ST2_Development_Reseau_Masque_Poids_Adaptatif_0.69322.zip
score=.6932202408789294
oof=st2_adaptive_gate_oof.csv.gz
if [ -n "$settings" ]; then
  b=$(PYTHONPATH=repo python verify_st2_candidate.py st2_source_attention "$settings" Attention_Votes)
  anc=$(printf '%s' "$b" | python -c 'import json,sys;print(json.load(sys.stdin)["zip"])')
  score=$(printf '%s' "$b" | python -c 'import json,sys;print(json.load(sys.stdin)["score"])')
  OPENBLAS_NUM_THREADS=1 PYTHONPATH=repo python st2_promote_attention_oof.py "$settings"
  oof=st2_source_attention_anchor_oof.csv.gz
fi
echo "Exact Development anchor: $anc ($score)"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NET_THREADS=4 PYTHONPATH=${ST2_EXTRA_PYTHONPATH:-.}:repo python -u st2_dino_rank8.py --anchor "$anc" --anchor-score "$score" --oof "$oof"
