"""Recompute saved-prediction C-index and IPCW AUC; no fitting or GPU use."""
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
from protocol import *
from finish import predictions


def main():
    c,_,_=inputs()
    expected=pd.read_csv(HERE/'fold_metrics.csv')
    checked=0;max_auc_error=0.
    for variant in ['A','B','C','D']:
        root=HERE/'results'/variant if variant in ['A','B'] else Path(SOURCES[variant]['results'])
        for fold in range(5):
            row=expected[expected.variant.eq(variant)&expected.fold.eq(fold)].iloc[0]
            for split in ['train','val']:
                r,ref=predictions(root,fold,split,c)
                score=concordance_index_censored(ref.event.astype(bool),ref.time,r)[0]
                assert np.isclose(score,row[f'{split}_cindex'],rtol=0,atol=1e-7)
                if split=='val':
                    fit=c[c.split.ne(fold)]
                    yt=Surv.from_arrays(fit.event.astype(bool),fit.time)
                    yv=Surv.from_arrays(ref.event.astype(bool),ref.time)
                    for month in [36,60]:
                        auc=cumulative_dynamic_auc(yt,yv,r,[month])[0][0]
                        error=abs(float(auc)-row[f'auc_{month}m'])
                        assert error<1e-7,(variant,fold,month,error)
                        max_auc_error=max(max_auc_error,error)
                checked+=1
    assert json.loads((HERE/'status.json').read_text())['state']=='completed'
    assert len(list((HERE/'completed').glob('fold_*.json')))==5
    for name,count in [('fold_metrics.csv',20),('query_controls_by_fold.csv',30),
                       ('uniform_inference_by_fold.csv',20),('paired_differences.csv',15)]:
        assert len(pd.read_csv(HERE/name))==count,name
    dump(HERE/'publication_audit.json',dict(passed=True,prediction_sets_checked=checked,
        auc_values_recomputed=40,max_auc_abs_error=max_auc_error,
        identity_labels_and_fold_membership_checked=True,
        audit_scope='saved predictions and completed artifacts; no retraining',
        current_source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
    print('PASS: 40 Train/Val prediction sets, 40 AUC values, completion and output counts')


if __name__=='__main__':main()
