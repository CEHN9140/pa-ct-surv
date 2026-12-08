"""Fixed-model repeated subbag stability and modality-zeroing diagnostics."""
from protocol import *
import numpy as np,pandas as pd,torch,yaml
from scipy.stats import spearmanr
from sksurv.metrics import concordance_index_censored
from dataset import RadiomicsPaDataset,build_dataloader
from models import MultiViewTeacher,sample_subbag
REPEATS=10

def ci(e,t,r):return float(concordance_index_censored(np.asarray(e,bool),np.asarray(t,dtype=np.float32),np.asarray(r))[0])
def sign(x):return np.where(x>1e-8,1,np.where(x< -1e-8,-1,0))

def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    torch.set_num_threads(1);c,x,_=inputs();rows=[];maskrows=[];perturb=[];gradient=[];epochrows=[]
    for fold in range(5):
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));data=RadiomicsPaDataset(c,x,tr)
        for arm in ('A','B','C'):
            base=HERE;source=arm
            if arm in REFERENCES:
                folder,source=REFERENCES[arm];base=ROOT/'tests'/folder
            ck=base/'checkpoints'/source/f'fold_{fold}';res=base/'results'/source/f'fold_{fold}'
            model=MultiViewTeacher(**yaml.safe_load((ck/'model_config.yaml').read_text())).cuda().eval()
            model.load_state_dict(torch.load(ck/'best_model.pth',map_location='cuda',weights_only=True))
            for split,indices in [('train',tr),('val',va)]:
                loader=build_dataloader(data,indices,batch_size=32,num_workers=0)
                full=[];zero_ct=[];zero_pa=[];events=[];times=[];ids=[]
                with torch.no_grad():
                    for ct,pa,e,t,case in loader:
                        ct,pa=ct.cuda(),pa.cuda();full.extend(model(ct,pa)[0].cpu().tolist())
                        zero_ct.extend(model(torch.zeros_like(ct),pa)[0].cpu().tolist())
                        zero_pa.extend(model(ct,torch.zeros_like(pa))[0].cpu().tolist())
                        events.extend(e.tolist());times.extend(t.tolist());ids.extend(case)
                full=np.asarray(full);events=np.asarray(events,bool);times=np.asarray(times,dtype=np.float32)
                original=pd.read_csv(res/f'{split}_predictions.csv',dtype={'case_id':str})
                assert ids==original.case_id.tolist();np.testing.assert_allclose(full,original.risk_score,atol=2e-6,rtol=2e-6)
                fullci=ci(events,times,full)
                for name,risk in [('full',full),('ct_zero',zero_ct),('pa_zero',zero_pa)]:
                    v=ci(events,times,risk);maskrows.append(dict(arm=arm,fold=fold,split=split,mode=name,cindex=v,delta_from_full=v-fullci))
                comparable=events[:,None]&((times[:,None]<times[None,:])|((times[:,None]==times[None,:])&~events[None,:]))
                a,b=np.where(comparable);fullsign=sign(full[a]-full[b]);samples=[];corrs=[];flips=[];cis=[]
                for repeat in range(REPEATS):
                    generator=torch.Generator().manual_seed(823000+fold*1000+repeat+(100 if split=='val' else 0))
                    risks=[]
                    with torch.no_grad():
                        for ct,pa,_,_,_ in loader:
                            sub,_=sample_subbag(pa.cuda(),generator,keep=20)
                            risks.extend(model(ct.cuda(),sub)[0].cpu().tolist())
                    risks=np.asarray(risks);samples.append(risks)
                    mse=float(np.mean((risks-full)**2));rho=float(spearmanr(full,risks).statistic)
                    flip=float(np.mean(sign(risks[a]-risks[b])!=fullsign));subci=ci(events,times,risks)
                    corrs.append(rho);flips.append(flip);cis.append(subci)
                    perturb.append(dict(arm=arm,fold=fold,split=split,repeat=repeat,subbag_cindex=subci,delta_cindex=subci-fullci,
                        risk_mse=mse,variance_normalized_risk_mse=mse/max(float(full.var()),1e-12),spearman_with_full=rho,
                        comparable_pair_flip_fraction=flip))
                stack=np.stack(samples)
                rows.append(dict(arm=arm,fold=fold,split=split,repeats=REPEATS,full_cindex=fullci,
                    subbag_cindex_mean=float(np.mean(cis)),subbag_cindex_std=float(np.std(cis)),
                    eval_consistency_mse=float(np.mean((stack-full[None,:])**2)),
                    variance_normalized_eval_mse=float(np.mean((stack-full[None,:])**2)/max(float(full.var()),1e-12)),
                    within_patient_subbag_risk_std_mean=float(stack.std(0).mean()),
                    spearman_with_full_mean=float(np.mean(corrs)),comparable_pair_flip_fraction_mean=float(np.mean(flips))))
            if arm in ARMS:
                gr=pd.read_csv(ck/'gradient_steps.csv');ep=pd.read_csv(ck/'epoch_multiview.csv')
                assert np.isfinite(gr.select_dtypes(include='number')).all().all()
                gradient.append(dict(arm=arm,fold=fold,updates=len(gr),epochs=int(gr.epoch.max()),
                    train_online_consistency=float(gr.consistency.mean()),
                    cox_risk_gradient_norm=float(gr.cox_risk_gradient_norm.mean()),
                    consistency_risk_gradient_norm=float(gr.consistency_risk_gradient_norm.mean()),
                    weighted_consistency_risk_gradient_norm=float(gr.weighted_consistency_risk_gradient_norm.mean())))
                epochrows.extend(ep.assign(arm=arm,fold=fold).to_dict('records'))
            del model;torch.cuda.empty_cache();print('DIAGNOSTIC COMPLETE',arm,fold,flush=True)
    for name,records,groups in [('stability',rows,['arm','split']),('modality_ablation',maskrows,['arm','split','mode']),('gradient',gradient,['arm'])]:
        df=pd.DataFrame(records);df.to_csv(HERE/f'{name}_by_fold.csv',index=False)
        df.groupby(groups).mean(numeric_only=True).drop(columns='fold').to_csv(HERE/f'{name}_summary.csv')
    pd.DataFrame(perturb).to_csv(HERE/'subbag_repeat_metrics.csv',index=False)
    pd.DataFrame(epochrows).to_csv(HERE/'epoch_multiview_metrics.csv',index=False)
    dump(HERE/'diagnostic_verification.json',dict(complete=True,device='cuda',models=15,full_prediction_replay=True,
        full_and_masked_eval=True,modality_zeroing=True,subbag_repeats=REPEATS,
        paired_sampling='same fold/split/repeat RNG seeds across model arms',training_gradient_summary=True))
if __name__=='__main__':main()
