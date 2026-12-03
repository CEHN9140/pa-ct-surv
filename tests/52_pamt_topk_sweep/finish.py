"""Only completed five-fold runs enter the public aggregate; no patient IDs."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sksurv.metrics import concordance_index_censored


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--home',type=Path,required=True)
    home=ap.parse_args().home
    folders=sorted((home/'results').iterdir())
    expected=7 if home.name.startswith('52_') else 5
    assert len(folders)==expected
    frames=[]
    for p in folders:
        assert json.loads((p/'completed.json').read_text())['folds']==5
        d=pd.read_csv(p/'metrics.csv')
        d=d[d.fold.astype(str).isin([str(i) for i in range(5)])].copy()
        assert len(d)==5
        assert int(d.n_val.sum())==721
        validation_ids=[]
        for _,row in d.iterrows():
            fold=int(row.fold)
            for split in ['train','val']:
                predictions=pd.read_csv(p/f'fold_{fold}'/f'{split}_predictions.csv',dtype={'case_id':str})
                assert not predictions.case_id.duplicated().any()
                c=concordance_index_censored(predictions['dfs.status'].astype(bool).to_numpy(),
                    predictions['dfs.month'].to_numpy(),predictions.risk_score.to_numpy())[0]
                assert np.isclose(c,row[f'{split}_cindex'],atol=1e-7)
                if split=='val':
                    validation_ids.extend(predictions.case_id)
        assert len(validation_ids)==len(set(validation_ids))==721
        frames.append(d.assign(setting=p.name))
    d=pd.concat(frames,ignore_index=True)
    keys=['train_cindex','val_cindex','train_loss','val_loss','auc_36m','auc_60m','gap']
    assert d[keys].notna().all().all()
    d.to_csv(home/'fold_metrics.csv',index=False)
    summary=d.groupby('setting')[keys].agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary.to_csv(home/'summary.csv')
    reference=''
    if home.name.startswith('53_'):
        control=home.parent/'52_pamt_topk_sweep/summary.csv'
        if control.exists():
            row=pd.read_csv(control).set_index('setting').loc['topk_2']
            reference=('\n\nMatched EAGLE Top25 / PAMT Top2 GPU control (experiment52): '
                f'Train C={row.train_cindex_mean:.4f}, Val C={row.val_cindex_mean:.4f}, '
                f'AUC36={row.auc_36m_mean:.4f}, AUC60={row.auc_60m_mean:.4f}. '
                'All patch-count variants reuse previously saved full Virchow2 embeddings '
                'and the original frozen CHIEF ranking; no new feature extraction is required.\n')
    (home/'report.md').write_text('# Thesis-matched exploratory sweep\n\n'+summary.to_markdown()+reference+
        '\n\nSingle seed, Outer Val selects checkpoint; not independent or nested validation. '+
        'TopK uses original summed loss; loss scale changes with K. '+
        'For patch count, insufficient bags retain all available patches.\n')
    (home/'verification.json').write_text(json.dumps(dict(complete=True,settings=expected,folds=5)))


if __name__=='__main__':
    main()
