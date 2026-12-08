"""Conditional frozen-feature probes; not independent nested encoder evaluation."""
from protocol import *
import importlib.util,numpy as np,pandas as pd,torch,yaml,joblib
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from dataset import RadiomicsPaDataset,build_dataloader
from models import RepresentationTeacher
from trainer import partition_rnc
from survrnc import SurvRNCLoss
RIDGE_SOURCE=ROOT/'tests/fold_difficulty_analysis/pathology_stage5/ridge.py'
spec=importlib.util.spec_from_file_location('ridge74',RIDGE_SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
ALPHAS=(1.,10.,100.,1000.,10000.)

def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    torch.set_num_threads(1);c,x,_=inputs();rows=[];probes=[];cvrows=[];grads=[]
    for fold in range(5):
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));data=RadiomicsPaDataset(c,x,tr)
        for arm in ('A','D','E','F'):
            base=HERE;source=arm
            if arm in REFERENCES:
                folder,source=REFERENCES[arm];base=ROOT/'tests'/folder
            ck=base/'checkpoints'/source/f'fold_{fold}';res=base/'results'/source/f'fold_{fold}'
            model=RepresentationTeacher(**yaml.safe_load((ck/'model_config.yaml').read_text())).cuda().eval()
            model.load_state_dict(torch.load(ck/'best_model.pth',map_location='cuda',weights_only=True))
            representations={};targets={}
            for split,indices in [('train',tr),('val',va)]:
                zs=[];risks=[];times=[];events=[];ids=[]
                with torch.no_grad():
                    for ct,pa,event,time,case_id in build_dataloader(data,indices,batch_size=32,num_workers=0):
                        out=model(ct.cuda(),pa.cuda());risks.extend(out[0].cpu().tolist());zs.append(out[3].cpu())
                        times.extend(time.tolist());events.extend(event.tolist());ids.extend(case_id)
                z=torch.cat(zs);original=pd.read_csv(res/f'{split}_predictions.csv',dtype={'case_id':str})
                assert ids==original.case_id.tolist()
                np.testing.assert_allclose(risks,original.risk_score,atol=2e-6,rtol=2e-6)
                rnc,skipped=partition_rnc(SurvRNCLoss(),z.to('cuda'),times,events,torch.device('cuda'))
                ev=np.asarray(events,bool);tt=np.asarray(times,dtype=np.float32)
                dist=pdist(z.numpy()[ev],metric='euclidean');td=pdist(tt[ev,None],metric='cityblock')
                corr=float(spearmanr(dist,td).statistic) if np.std(dist)>0 and np.std(td)>0 else np.nan
                rows.append(dict(arm=arm,fold=fold,split=split,rnc_eval_fixed_partition=rnc,rnc_skipped_batches=skipped,
                    event_distance_time_spearman=corr,event_patients=int(ev.sum()),event_pairs=len(dist),feature_norm_mean=float(z.norm(dim=-1).mean())))
                representations[split]=z.numpy().astype(np.float64);targets[split]=Surv.from_arrays(ev,tt)
            private=HERE/'probe_private'/arm/f'fold_{fold}';private.mkdir(parents=True,exist_ok=False)
            fit,alpha,cv,roles=module.fit_outer(representations['train'],targets['train'],seed=123,alphas=ALPHAS)
            joblib.dump(fit,private/'ridge.joblib')
            for split in ('train','val'):
                pred=fit.predict(representations[split]);target=targets[split]
                ci=concordance_index_censored(target['event'],target['time'],pred)[0]
                probes.append(dict(arm=arm,fold=fold,split=split,alpha=alpha,cindex=float(ci)))
                np.savez_compressed(private/f'{split}_features_and_probe.npz',features=representations[split],prediction=pred,events=target['event'],times=target['time'])
            cvrows.extend(dict(arm=arm,fold=fold,**r) for r in cv)
            if arm in ('D','E','F'):
                gr=pd.read_csv(ck/'gradient_steps.csv')
                for key in ('cox_feature_gradient_norm','rnc_feature_gradient_norm','weighted_rnc_feature_gradient_norm'):
                    assert np.isfinite(gr[key]).all()
                grads.append(dict(arm=arm,fold=fold,updates=len(gr),
                    cox_feature_gradient_norm=float(gr.cox_feature_gradient_norm.mean()),
                    rnc_feature_gradient_norm=float(gr.rnc_feature_gradient_norm.mean()),
                    weighted_rnc_feature_gradient_norm=float(gr.weighted_rnc_feature_gradient_norm.mean()),
                    rnc_skipped_fraction=float((gr.valid_anchors==0).mean()),
                    mean_rnc_online=float(gr.rnc.mean()),mean_cox_online=float(gr.cox.mean()),
                    weighted_to_cox_ratio_of_means=float(gr.weighted_rnc_feature_gradient_norm.mean()/gr.cox_feature_gradient_norm.mean()),
                    weighted_to_cox_median_step_ratio=float((gr.weighted_rnc_feature_gradient_norm/gr.cox_feature_gradient_norm.clip(lower=1e-12)).median())))
            del model;torch.cuda.empty_cache()
            print('DIAGNOSTIC COMPLETE',arm,fold,alpha,flush=True)
    for name,records,groups in [('representation',rows,['arm','split']),('ridge_probe',probes,['arm','split']),('gradient',grads,['arm'])]:
        df=pd.DataFrame(records);df.to_csv(HERE/f'{name}_by_fold.csv',index=False)
        df.groupby(groups).mean(numeric_only=True).drop(columns='fold').to_csv(HERE/f'{name}_summary.csv')
    pd.DataFrame(cvrows).to_csv(HERE/'ridge_inner_fits.csv',index=False)
    dump(HERE/'representation_verification.json',dict(complete=True,models=20,frozen_probe_outer_fits=20,
        inner_candidate_fits=len(cvrows),feature_model_risks_replayed=True,
        ridge_alphas=ALPHAS,selection='three-fold event-stratified within Outer Train; conditional on learned features',
        limitation='encoder learned from full Outer Train and checkpoint selected on Outer Val; not strictly nested encoder evaluation'))
if __name__=='__main__':main()
