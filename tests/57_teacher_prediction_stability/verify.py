"""Cross-check public matrix summaries, pair credits and source C-index means."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main():
    f=pd.read_csv(HERE/'fold_model_metrics.csv')
    c=pd.read_csv(HERE/'default_corrections_by_fold.csv')
    assert len(f)==len(c)==144*5*4
    np.testing.assert_array_equal(f.correct+f.wrong+f.tied,f.pairs)
    np.testing.assert_allclose(f.cindex,(f.correct+.5*f.tied)/f.pairs,atol=1e-12)
    np.testing.assert_allclose(c.net_credit,c.corrected-c.destroyed+.5*(c.tie_gain-c.tie_loss),atol=1e-12)
    np.testing.assert_allclose(c.delta_cindex,c.net_credit/c.pairs,atol=1e-12)
    for value in ['correct','wrong','tied','pairs']:
        v=f.pivot(index=['configuration','fold'],columns='stratum',values=value)
        np.testing.assert_array_equal(v.Overall,v.EE+v.EC)
    catalog=pd.read_csv(HERE/'model_catalog.csv').set_index('name')
    means=f[f.stratum.eq('Overall')].groupby('configuration').cindex.mean()
    np.testing.assert_allclose(means,catalog.loc[means.index].val_cindex,atol=1e-12)
    for name,diag in [('spearman_fold_mean.csv',1),('error_jaccard_Overall_fold_mean.csv',1),
                      ('error_jaccard_EE_fold_mean.csv',1),('error_jaccard_EC_fold_mean.csv',1),
                      ('opposite_order_fold_mean.csv',0)]:
        matrix=pd.read_csv(HERE/name,index_col='configuration')
        assert matrix.shape==(144,144) and list(matrix.index)==list(matrix.columns)
        np.testing.assert_allclose(matrix,matrix.T,atol=1e-6)
        np.testing.assert_allclose(np.diag(matrix),diag,atol=1e-6)
        assert np.isfinite(matrix.to_numpy()).all()
    base=c[c.configuration.eq('full_p25_k2_w10')]
    np.testing.assert_allclose(base[['corrected','destroyed','net_credit','delta_cindex']],0,atol=1e-12)
    summary=pd.read_csv(HERE/'consensus_error_summary.csv').set_index('stratum')
    assert summary.loc['Overall','pairs']==25723
    assert summary.loc['Overall','always_wrong']==summary.loc['EE','always_wrong']+summary.loc['EC','always_wrong']
    verification=json.loads((HERE/'verification.json').read_text())
    verification.update(public_aggregate_checks_passed=True,ee_ec_partition_verified=True,
                        default_correction_decomposition_verified=True,source_grid_means_reproduced=True)
    (HERE/'verification.json').write_text(json.dumps(verification,indent=2))
    print('Verified720 model-fold C-index decompositions, matrices, EE/EC counts and all default corrections')


if __name__=='__main__':main()
