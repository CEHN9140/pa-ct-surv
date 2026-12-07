"""Freeze the archived thesis multimodal teacher; Train targets only."""
import torch,joblib
from protocol import *
from dataset import RadiomicsPaDataset
from model.radiomics import RadiomicsTeacher
from objectives import fit_baseline,log_bins


def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);c,x=inputs()
    for fold in range(5):
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold))
        ck=TEACHER/'模型与配置'/f'fold_{fold}';cfg=yaml.safe_load((ck/'model_config.yaml').read_text())
        data=RadiomicsPaDataset(c,x,tr);old=joblib.load(ck/'preprocessor.joblib').named_steps['scale'];now=data.preprocessor.named_steps['scale']
        np.testing.assert_array_equal(old.mean_,now.mean_);np.testing.assert_array_equal(old.scale_,now.scale_)
        model=RadiomicsTeacher(**cfg).cuda().eval().requires_grad_(False)
        model.load_state_dict(torch.load(ck/'best_model.pth',map_location='cuda',weights_only=True))
        capture={}
        def before(module,args):capture['features']=args[0]
        hook=model.fusion.net[-1].register_forward_pre_hook(before)
        replay=[];features=[]
        with torch.no_grad():
            for start in range(0,len(tr),32):
                ii=tr[start:start+32];risk=model(data.features[ii].cuda(),torch.stack([data.path_features[k] for k in ii]).cuda())[0]
                replay.extend(risk.cpu().numpy());features.append(capture['features'].cpu().numpy())
        hook.remove()
        saved=pd.read_csv(TEACHER/'结果'/f'fold_{fold}/train_predictions.csv',dtype={'case_id':str}).set_index('case_id')
        assert set(saved.index)==set(c.iloc[tr].case_id);saved=saved.loc[c.iloc[tr].case_id]
        assert np.array_equal(saved['dfs.status'],c.iloc[tr].event);np.testing.assert_allclose(saved['dfs.month'],c.iloc[tr].time)
        risk=saved.risk_score.to_numpy();np.testing.assert_allclose(replay,risk,atol=2e-5,rtol=2e-5)
        feat=np.concatenate(features);assert feat.shape==(len(tr),128) and np.isfinite(feat).all()
        baseline=fit_baseline(risk,c.iloc[tr].time,c.iloc[tr].event)
        targets=np.full(len(c),np.nan);emb=np.full((len(c),128),np.nan,dtype=np.float32);lp=np.full((len(c),3),np.nan)
        targets[tr]=risk;emb[tr]=feat;lp[tr]=log_bins(torch.tensor(risk),baseline).numpy()
        assert np.isnan(targets[va]).all() and np.isnan(emb[va]).all() and np.isnan(lp[va]).all()
        out=HERE/'private/teacher';out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/f'fold_{fold}.npz',risk=targets,features=emb,logp=lp,case_ids=c.case_id.to_numpy(dtype=str))
        dump(out/f'fold_{fold}_audit.json',dict(fold=fold,checkpoint_sha256=sha(ck/'best_model.pth'),
            source_prediction_sha256=sha(TEACHER/'结果'/f'fold_{fold}/train_predictions.csv'),
            max_risk_replay_error=float(np.max(np.abs(np.asarray(replay)-risk))),feature_dim=128,
            baseline_origin=baseline[0],baseline_hazard=baseline[1].tolist(),targets_train_only=True,device='cuda'))
        del model,data;torch.cuda.empty_cache()
        print('TEACHER TARGETS READY',fold,flush=True)
    dump(HERE/'teacher_prepared.json',dict(complete=True,folds=5,teacher=str(TEACHER),device='cuda'))


if __name__=='__main__':main()
