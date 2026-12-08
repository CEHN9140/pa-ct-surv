"""Replay both phases and verify the fixed train-calibrated ensemble lineage."""
from protocol import *
import torch,pandas as pd,joblib,yaml
from dataset import RadiomicsPaDataset,build_dataloader
from models import Teacher,SOURCE
from visualization.survival_plots import read_predictions,fold_metrics
from analysis import calibrate
from sksurv.metrics import concordance_index_censored

def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    torch.set_num_threads(1);cfg=json.loads((HERE/'experiment_config.json').read_text());c,x,_=inputs();maxerr=0.;models=0
    assert json.loads((HERE/'status.json').read_text())['state']=='completed'
    for name,digest in cfg['source_sha256'].items():assert sha(HERE/name)==digest,name
    for path,digest in cfg['dependency_sha256'].items():assert sha(ROOT/path)==digest,path
    public_roles=json.loads((HERE/'partition_manifest.json').read_text())
    for fold in range(5):
        fit,stop,tr,va=partition(c,fold);roles=roles_info(c,fold);assert roles==public_roles[str(fold)]
        outerframes={};initials=[]
        for seed in SEEDS:
            root=HERE/'results'/f'seed_{seed}'/f'fold_{fold}';ckroot=HERE/'checkpoints'/f'seed_{seed}'/f'fold_{fold}'
            done=json.loads((root/'completed.json').read_text());assert done['complete'] and done['roles']==roles
            a=json.loads((root/'inner/started.json').read_text());b=json.loads((root/'outer/started.json').read_text())
            assert a['initial_parameter_digest']==b['initial_parameter_digest'];initials.append(a['initial_parameter_digest'])
            si=json.loads((ckroot/'inner/selection.json').read_text());so=json.loads((ckroot/'outer/selection.json').read_text())
            assert si['selected_epoch']==so['selected_epoch']==done['selected_epoch']
            assert not so['outer_val_access_during_refit'] and so['epochs_run']==so['selected_epoch']
            innerlog=pd.read_csv(ckroot/'inner/epoch_selection.csv');outerlog=pd.read_csv(ckroot/'outer/epoch_refit.csv')
            assert int(innerlog.loc[innerlog.stop_cindex.idxmax(),'epoch'])==si['selected_epoch']
            assert len(outerlog)==so['selected_epoch']
            for phase,train,held in [('inner',fit,stop),('outer',tr,va)]:
                data=RadiomicsPaDataset(c,x,train);ck=ckroot/phase;res=root/phase
                pre=joblib.load(ck/'preprocessor.joblib');assert int(pre.named_steps['scale'].n_samples_seen_)==len(train)
                np.testing.assert_allclose(pre.transform(x.iloc[held]),data.preprocessor.transform(x.iloc[held]),atol=0,rtol=0)
                model=Teacher(**yaml.safe_load((ck/'model_config.yaml').read_text())).cuda().eval()
                model.load_state_dict(torch.load(ck/'best_model.pth',map_location='cuda',weights_only=True));expected=json.loads((res/'metrics.json').read_text())
                frames={}
                for split,idx in [('train',train),('val',held)]:
                    r=[];ids=[];t=[];e=[]
                    with torch.no_grad():
                        for ct,pa,event,time,case in build_dataloader(data,idx,batch_size=32,num_workers=0):
                            r.extend(model(ct.cuda(),pa.cuda())[0].cpu().tolist());ids.extend(case);t.extend(time.tolist());e.extend(event.tolist())
                    stored=read_predictions(res/f'{split}_predictions.csv');assert ids==stored.case_id.tolist()
                    np.testing.assert_array_equal(np.asarray(t,np.float32),stored['dfs.month'].to_numpy(np.float32))
                    np.testing.assert_array_equal(e,stored['dfs.status'])
                    np.testing.assert_allclose(r,stored.risk_score,atol=2e-6,rtol=2e-6)
                    maxerr=max(maxerr,float(np.max(np.abs(np.asarray(r)-stored.risk_score))))
                    ci=concordance_index_censored(np.asarray(e,bool),np.asarray(t),np.asarray(r))[0]
                    assert abs(ci-expected[f'{split}_cindex'])<1e-10
                    frames[split]=stored
                _,m=fold_metrics(frames['train'],frames['val'],(36.,60.))
                for key in ('auc_36m','auc_60m'):np.testing.assert_allclose(m[key],expected[key],atol=1e-12,rtol=1e-12)
                if phase=='inner':assert abs(expected['val_cindex']-si['selection_cindex'])<1e-10
                else:outerframes[seed]=frames
                del model;torch.cuda.empty_cache();models+=1
                print('PASS',seed,fold,phase,flush=True)
        assert len(set(initials))==3,'Different seeds must have different initialization'
        et,ev,mu,sd=calibrate(np.stack([outerframes[s]['train'].risk_score for s in SEEDS]),np.stack([outerframes[s]['val'].risk_score for s in SEEDS]))
        calibration=pd.read_csv(HERE/'ensemble_calibration.csv');calibration=calibration[calibration.fold==fold].set_index('seed').loc[list(SEEDS)]
        np.testing.assert_allclose(mu,calibration.train_risk_mean,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(sd,calibration.train_risk_population_std,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(calibration.weight,1/3)
        ensemble={}
        for split,risk in [('train',et),('val',ev)]:
            f=read_predictions(HERE/'ensemble_private'/f'fold_{fold}'/f'{split}_predictions.csv')
            assert f.case_id.tolist()==outerframes[SEEDS[0]][split].case_id.tolist()
            np.testing.assert_allclose(risk,f.risk_score,atol=1e-12,rtol=1e-12);ensemble[split]=f
        _,m=fold_metrics(ensemble['train'],ensemble['val'],(36.,60.));expected=json.loads((HERE/'ensemble_private'/f'fold_{fold}'/'metrics.json').read_text())
        for key in ('train_cindex','val_cindex','auc_36m','auc_60m'):np.testing.assert_allclose(m[key],expected[key],atol=1e-12,rtol=1e-12)
    assert models==30
    dump(HERE/'audit.json',dict(complete=True,device='cuda',models_replayed=30,prediction_sets_replayed=60,
         ensemble_prediction_sets_verified=10,max_risk_replay_error=maxerr,
         inner_roles_shared_and_scalers_fit_only=True,outer_refit_scalers_train_only=True,
         selection_stop_only=True,outer_fixed_epoch_counts_verified=True,
         fresh_reinitialization_verified=True,distinct_seed_initialization_verified=True,
         ensemble_train_only_calibration_verified=True,cindex_and_auc_recomputed=True,training_sources_unchanged=True))
if __name__=='__main__':main()
