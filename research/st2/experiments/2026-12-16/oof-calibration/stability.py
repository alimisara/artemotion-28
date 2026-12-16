"""Leave one fold out of calibration selection. Base OOF networks remain fixed."""
import pandas as pd
from pathlib import Path
out=Path('lang_run')
df=pd.read_csv(out/'grid.csv')
rows=[]
for i in range(3):
    other=[f'fold{k}' for k in range(3) if k!=i]
    # Mask deltas in grid.csv pool all folds, so exclude them here.
    eligible=df[df[other].max(axis=1)<=0]
    selected=eligible.loc[eligible[other].mean(axis=1).idxmin()]
    rows.append(dict(held_out=i,rule=selected.rule,coefficient=selected.coefficient,
                     selection_delta=selected[other].mean(),held_out_delta=selected[f'fold{i}']))
report=pd.DataFrame(rows)
report.to_csv(out/'stability.csv',index=False)
print(report.to_string(index=False))
print(report.held_out_delta.mean())
