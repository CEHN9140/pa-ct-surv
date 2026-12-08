"""Replay all selected GPU models; publish only aggregate audit evidence."""
from protocol import *
import joblib,numpy as np,pandas as pd,torch,yaml
from models import RepresentationTeacher,SOURCE
from dataset import RadiomicsPaDataset,build_dataloader
from visualization.survival_plots import read_predictions,fold_metrics
from sksurv.metrics import concordance_index_censored


def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for replay')
    torch.set_num_threads(1);c,x,_=inputs();records=[]
    cfg=json.loads((HERE/'experiment_config.json').read_text())
    assert json.loads((HERE/'status.json').read_text())['state']=='completed'
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==cfg['shared_model_sha256']
    assert hashlib.sha256((HERE/'vendor/rnc_loss_official.py').read_bytes()).hexdigest()==cfg['vendor_loss_sha256']
    assert hashlib.sha256((ROOT/'tests/fold_difficulty_analysis/pathology_stage5/ridge.py').read_bytes()).hexdigest()==cfg['ridge_source_sha256']
    assert hashlib.sha256((ROOT/'pact_train.py').read_bytes()).hexdigest()==cfg['main_trainer_sha256']
    for name,digest in cfg['source_sha256'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest,name
    for fold in range(5):
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold))
        data=RadiomicsPaDataset(c,x,tr)
        for arm in ('A','B','C','D'):
            base=HERE;source_arm=arm
            if arm in REFERENCES:
                folder,source_arm=REFERENCES[arm];base=ROOT/'tests'/folder
            ck=base/'checkpoints'/source_arm/f'fold_{fold}';out=base/'results'/source_arm/f'fold_{fold}'
            mc=yaml.safe_load((ck/'model_config.yaml').read_text())
            model=RepresentationTeacher(**mc).cuda().eval()
            model.load_state_dict(torch.load(ck/'best_model.pth',map_location='cuda',weights_only=True))
            expected=json.loads((out/'metrics.json').read_text())
            pre=joblib.load(ck/'preprocessor.joblib')
            # The stored preprocessor is a train-fitted sklearn Pipeline.
            np.testing.assert_allclose(pre.transform(x.iloc[va]),data.preprocessor.transform(x.iloc[va]),rtol=0,atol=0)
            for split,indices in [('train',tr),('val',va)]:
                risks=[];ids=[];times=[];events=[]
                loader=build_dataloader(data,indices,batch_size=32,num_workers=0)
                with torch.no_grad():
                    for ct,pa,event,time,case_id in loader:
                        risks.extend(model(ct.cuda(),pa.cuda())[0].cpu().tolist())
                        ids.extend(case_id);times.extend(time.tolist());events.extend(event.tolist())
                stored=pd.read_csv(out/f'{split}_predictions.csv',dtype={'case_id':str})
                assert ids==stored.case_id.tolist()
                # Training exports float32 follow-up times using their short CSV representation.
                np.testing.assert_array_equal(np.asarray(times,dtype=np.float32),stored['dfs.month'].to_numpy(dtype=np.float32))
                np.testing.assert_array_equal(events,stored['dfs.status'].to_numpy())
                np.testing.assert_allclose(risks,stored.risk_score,atol=2e-6,rtol=2e-6)
                ci=concordance_index_censored(np.asarray(events,dtype=bool),np.asarray(times),np.asarray(risks))[0]
                assert abs(ci-expected[f'{split}_cindex'])<1e-10
            _,metrics=fold_metrics(read_predictions(out/'train_predictions.csv'),
                                 read_predictions(out/'val_predictions.csv'),(36.,60.))
            for key in ('auc_36m','auc_60m'):
                np.testing.assert_allclose(metrics[key],expected[key],atol=1e-12,rtol=1e-12)
            records.append(dict(arm=arm,fold=fold,max_risk_replay_error=float(np.max(
                np.abs(np.asarray(risks)-stored.risk_score.to_numpy())))))
            print('PASS',arm,fold,flush=True)
            del model;torch.cuda.empty_cache()
    dump(HERE/'audit.json',dict(complete=True,device='cuda',models_replayed=20,prediction_sets_replayed=40,
         cindex_and_auc_recomputed=True,train_only_preprocessors_verified=True,
         training_sources_unchanged=True,max_risk_replay_error=max(r['max_risk_replay_error'] for r in records)))


if __name__=='__main__':main()
