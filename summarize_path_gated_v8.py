"""Verify completed v8 pathology runs and compare matched ABMIL/Gated outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/pact_v8/pathology_gated_comparison'
OUT.mkdir(exist_ok=True)
rows, paired = [], []
metrics = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m', 'train_loss', 'val_loss']
for directory in sorted((ROOT/'results/pact_v8/pathology').glob('*_gabmil_*')):
    baseline = directory.with_name(directory.name.replace('_gabmil_', '_abmil_'))
    tables = {}
    for model, folder in [('ABMIL', baseline), ('Gated', directory)]:
        config = yaml.safe_load((folder/'run_config.yaml').read_text())
        frame = pd.read_csv(folder/'metrics.csv')
        frame = frame[pd.to_numeric(frame.fold, errors='coerce').notna()].copy()
        frame['fold'] = frame.fold.astype(int)
        frame = frame.set_index('fold').sort_index()
        assert list(frame.index) == list(range(5)), folder
        ids = []
        for fold in range(5):
            checkpoints = Path(config['checkpoint_root'])/f'fold_{fold}'
            assert (checkpoints/'best_model.pth').is_file() and (checkpoints/'last_model.pth').is_file()
            for split in ['train', 'val']:
                pred = pd.read_csv(folder/f'fold_{fold}/{split}_predictions.csv')
                value = concordance_index_censored(pred['dfs.status'].astype(bool), pred['dfs.month'], pred.risk_score)[0]
                assert abs(value-frame.loc[fold, f'{split}_cindex']) < 1e-6
                reference = pd.read_csv(baseline/f'fold_{fold}/{split}_predictions.csv')
                columns = ['case_id', 'dfs.month', 'dfs.status']
                pd.testing.assert_frame_equal(pred[columns].sort_values('case_id').reset_index(drop=True),
                                              reference[columns].sort_values('case_id').reset_index(drop=True))
                if split == 'val':
                    ids.extend(pred.case_id.tolist())
        assert len(ids) == len(set(ids)) == 721
        tables[model] = frame
        rows.append(dict(run_name=folder.name, model=model, **frame[metrics].mean().to_dict(),
                         val_fold_sd=frame.val_cindex.std(), gap=(frame.train_cindex-frame.val_cindex).mean()))
    for fold in range(5):
        a, g = tables['ABMIL'].loc[fold], tables['Gated'].loc[fold]
        paired.append(dict(run_name=directory.name, fold=fold, abmil_val=a.val_cindex,
                           gated_val=g.val_cindex, delta=g.val_cindex-a.val_cindex))
summary, folds = pd.DataFrame(rows), pd.DataFrame(paired)
summary.to_csv(OUT/'summary.csv', index=False)
folds.to_csv(OUT/'paired_folds.csv', index=False)
lines = ['# v8 Gated ABMIL matched comparison', '',
         'All 10 runs completed five folds. Train/Val C-index was recomputed from saved predictions; matched patient labels and 721 unique validation patients were verified for each run.', '',
         'Ordinary five-fold CV with outer validation choosing the best epoch; single seed 123. Results are exploratory, not nested CV or independent testing.', '',
         '| Configuration | Model | Train C | Val C | AUC36 | AUC60 | Gap |',
         '|---|---|---:|---:|---:|---:|---:|']
for row in rows:
    label = row['run_name'].split('_cv5_')[0]
    lines.append(f"| {label} | {row['model']} | {row['train_cindex']:.4f} | {row['val_cindex']:.4f} | {row['auc_36m']:.4f} | {row['auc_60m']:.4f} | {row['gap']:.4f} |")
lines += ['', '## Gated minus ordinary ABMIL', '', '| Configuration | Mean delta C | Positive folds | Fold deltas 0–4 |', '|---|---:|---:|---|']
for name, group in folds.groupby('run_name', sort=False):
    lines.append(f"| {name.split('_cv5_')[0]} | {group.delta.mean():+.4f} | {(group.delta>0).sum()}/5 | {', '.join(f'{v:+.4f}' for v in group.delta)} |")
(OUT/'report.md').write_text('\n'.join(lines)+'\n')
(OUT/'verification.json').write_text(json.dumps(dict(runs=10, folds=50, prediction_files=100,
    patients=721, cindex_recomputed=True, matched_labels=True), indent=2))
print('\n'.join(lines))
