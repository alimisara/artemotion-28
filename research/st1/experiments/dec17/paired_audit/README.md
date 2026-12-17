# Paired Development comparison

The archived lexical--DINO model and the later XLM-R fusion model were compared on the same 7,946 identifiable real/decoy caption pairs, covering 86 paintings and 28 languages. Each archive contains both required runs with all phase IDs, and its text predictions are invariant to the image swap. Neither gold labels nor Development metrics determined a new model or weight.

On this subset the multimodal macro-F1 changes from 0.56805 to 0.57057 and the text-only score from 0.56190 to 0.56858. The paired 95% painting-bootstrap interval for the multimodal change is [-0.00413, +0.01270]. The later model passes the image substitution test (263 real-only versus 215 decoy-only, one-sided exact p = 0.01573); its paired gain over its own text arm is inconclusive. The subset scores differ from the full Development scores 0.56634 and 0.56847. No new predictions or submission were produced by this audit.

The audit consumes two local Development archives and the official phase inputs and annotations. The archives' hashes are recorded in `paired_check.json`.

```sh
PYTHONPATH=. python research/st1/experiments/dec17/paired_audit/paired_check.py \
  --repo . --old /path/to/lexical-dino.zip --new /path/to/xlmr-fusion.zip
```
