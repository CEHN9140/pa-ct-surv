"""Frozen full versus uniform readout; preserve learned V/output maps and PA."""
from unittest.mock import patch
import joblib,torch
from torch.nn import functional as F
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc
from sksurv.util import Surv
from protocol import *
from models import MatchedTeacher,uniform_forward,value_readout


def comparable(t,e):
    e=np.asarray(e,bool);t=np.asarray(t)
    return np.where(e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:])))


def outcome(r,i,j):
    diff=r[i]-r[j];return np.where(diff>1e-8,1,np.where(diff<-1e-8,-1,0))


def subgroup(r,t,e):
    i,j=comparable(t,e);code=outcome(r,i,j)
    result={'val_cindex':float(concordance_index_censored(e.astype(bool),t,r)[0])}
    for name,mask in [('EE',e[j]>0),('EC',e[j]==0)]:
        result['val_'+name+'_cindex']=float(((code[mask]+1)/2).mean())
    return result


def run_fold(fold,data,cohort,groups,device):
    from scipy.stats import spearmanr
    va=np.flatnonzero(cohort.split.eq(fold));tr=np.flatnonzero(cohort.split.ne(fold))
    yt=Surv.from_arrays(cohort.iloc[tr].event.astype(bool),cohort.iloc[tr].time)
    yv=Surv.from_arrays(cohort.iloc[va].event.astype(bool),cohort.iloc[va].time)
    results=[];attn=[]
    for variant in ['C','D']:
        src=SOURCES[variant];checkpoint=Path(src['checkpoints'])/f'fold_{fold}'
        cfg=yaml.safe_load((checkpoint/'model_config.yaml').read_text())
        model=MatchedTeacher(variant=variant,**cfg).to(device).eval()
        model.load_state_dict(torch.load(checkpoint/'best_model.pth',map_location=device,weights_only=True))
        saved_pre=joblib.load(checkpoint/'preprocessor.joblib')
        np.testing.assert_array_equal(saved_pre.named_steps['scale'].mean_,data.preprocessor.named_steps['scale'].mean_)
        np.testing.assert_array_equal(saved_pre.named_steps['scale'].scale_,data.preprocessor.named_steps['scale'].scale_)
        ref=pd.read_csv(Path(src['results'])/f'fold_{fold}/val_predictions.csv',dtype={'case_id':str}).set_index('case_id')
        risks=[];uniform_risks=[];effective=[];patient_rows=[];capture={}
        def before(module,args):capture['tokens']=args[2]
        def after(module,args,output):capture['guided']=output[0]
        h1=model.coattn.register_forward_pre_hook(before);h2=model.coattn.register_forward_hook(after)
        max_error=0.;max_replay=0.
        with torch.no_grad():
            for index in va:
                ct,pa,event,tm,case_id=data[index];ct=ct.unsqueeze(0).to(device);pa=pa.unsqueeze(0).to(device)
                output=model(ct,pa,return_attention=True);risk=float(output[0].item());weights=output[-1]
                expected=float(ref.loc[case_id,'risk_score']);max_replay=max(max_replay,abs(risk-expected))
                np.testing.assert_allclose(risk,expected,atol=2e-4,rtol=2e-4)
                tokens=capture['tokens'];guided=capture['guided']
                beta=model.cross_pool(guided).softmax(1)
                w=(beta*weights).sum(1)
                actual=(beta*guided).sum(1)
                reconstructed=(w.unsqueeze(-1)*value_readout(model.coattn,tokens)).sum(1)
                error=float((actual-reconstructed).abs().max().item());max_error=max(max_error,error)
                torch.testing.assert_close(actual,reconstructed,atol=2e-4,rtol=2e-4)
                normalized=F.normalize(weights[0],dim=-1)
                cos=normalized@normalized.T;mask=~torch.eye(len(cos),device=device,dtype=torch.bool)
                qcos=float(cos[mask].mean().item())
                entropy=float((-(w.clamp_min(1e-12)*w.clamp_min(1e-12).log()).sum()/np.log(7)).item())
                effective.append(w[0].cpu().numpy())
                with patch.object(model.coattn,'forward',uniform_forward(model.coattn)):
                    uniform=float(model(ct,pa)[0].item())
                risks.append(risk);uniform_risks.append(uniform)
                patient_rows.append(dict(case_id=case_id,risk_full=risk,risk_uniform=uniform,
                    query_attention_cosine=qcos,effective_ct_entropy=entropy,
                    **{f'ct_weight_{name}':float(value) for name,value in zip(groups,w[0].cpu().numpy())}))
        h1.remove();h2.remove()
        r=np.asarray(risks);u=np.asarray(uniform_risks);t=cohort.iloc[va].time.to_numpy();e=cohort.iloc[va].event.to_numpy()
        actual_c=subgroup(r,t,e)['val_cindex']
        stored=pd.read_csv(Path(src['results'])/'metrics.csv')
        stored=stored[stored.fold.astype(str).eq(str(fold))].iloc[0]
        assert np.isclose(actual_c,stored.val_cindex,atol=1e-7,rtol=0)
        i,j=comparable(t,e);a=outcome(r,i,j);b=outcome(u,i,j)
        for mode,v in [('full',r),('uniform',u)]:
            row=dict(variant=variant,fold=fold,mode=mode,**subgroup(v,t,e))
            for month in [36,60]:row[f'auc_{month}m']=float(cumulative_dynamic_auc(yt,yv,v,[month])[0][0])
            results.append(row)
        for name,mask in [('Overall',np.ones(len(i),bool)),('EE',e[j]>0),('EC',e[j]==0)]:
            corrected=int(((a[mask]==-1)&(b[mask]==1)).sum());destroyed=int(((a[mask]==1)&(b[mask]==-1)).sum())
            net=float(((b[mask]-a[mask])/2).sum())
            attn.append(dict(variant=variant,fold=fold,stratum=name,pairs=int(mask.sum()),corrected=corrected,
                             destroyed=destroyed,net_credit=net,delta_cindex=net/mask.sum()))
        w=np.asarray(effective);z=w/np.linalg.norm(w,axis=1,keepdims=True);cos=z@z.T
        pair_cos=cos[np.triu_indices(len(w),1)]
        attention=dict(variant=variant,fold=fold,within_patient_query_cosine=float(np.mean([p['query_attention_cosine'] for p in patient_rows])),
            between_patient_effective_cosine_mean=float(pair_cos.mean()),between_patient_effective_cosine_median=float(np.median(pair_cos)),
            effective_ct_entropy=float(np.mean([p['effective_ct_entropy'] for p in patient_rows])),
            effective_ct_weight_sd_mean=float(w.std(axis=0).mean()),full_uniform_spearman=float(spearmanr(r,u).statistic),
            risk_change_rmse=float(np.sqrt(np.mean((u-r)**2))),pool_reconstruction_max_abs_error=max_error,
            checkpoint_replay_max_abs_error=max_replay)
        folder=HERE/'private/inference'/variant/f'fold_{fold}';folder.mkdir(parents=True)
        pd.DataFrame(patient_rows).to_csv(folder/'predictions.csv',index=False)
        np.savez_compressed(folder/'predictions.npz',full=r,uniform=u,time=t,event=e)
        dump(HERE/'inference'/variant/f'fold_{fold}/attention_summary.json',attention)
        del model;torch.cuda.empty_cache()
    dump(HERE/'inference'/f'fold_{fold}_metrics.json',results)
    dump(HERE/'inference'/f'fold_{fold}_pair_changes.json',attn)
