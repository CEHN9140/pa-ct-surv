"""Refresh the v8 index from fully completed five-fold metrics."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
result=ROOT/'results/pact_v8'
rows=[]
for path in sorted(result.glob('*/*/metrics.csv')):
    table=pd.read_csv(path)
    table['fold']=pd.to_numeric(table.fold,errors='coerce')
    table=table[table.fold.notna()]
    if len(table)==5 and set(table.fold)==set(range(5)):
        rows.append(table.assign(task=path.parent.parent.name,run_name=path.parent.name))
if not rows:
    raise RuntimeError('No complete five-fold v8 runs')
table=pd.concat(rows,ignore_index=True)
table.to_csv(result/'fold_metrics.csv',index=False)
keys=['task','run_name']
summary=table.groupby(keys)[['train_cindex','val_cindex','auc_36m','auc_60m','train_loss','val_loss']].mean()
summary['val_fold_sd']=table.groupby(keys).val_cindex.std()
summary.to_csv(result/'summary.csv')
print(summary.to_string())
