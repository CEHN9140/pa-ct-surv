"""Frozen readouts; no downstream teacher/student warm starts."""
import json
from pathlib import Path
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.exceptions import ConvergenceWarning
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'tests/37_prognostic_signal_audit'))
from common import PA, CT, BASE, COHORT, FEATURE, pairs
from dataset import (load_radiomics_cohort,load_radiomics_features,load_path_feature,
                     RadiomicsPaDataset,build_dataloader,cv_splits,cox_batch_sizes)
from model.radiomics import RadiomicsTeacher
from model.build import Pa_Model
from loss import cox_loss
from utils import seed_everything

ALPHAS=[1.,10.,100.,1000.,10000.,100000.]
RESULT=HERE/'results';PRIVATE=HERE/'private'


def inner_splits(event):
    return list(StratifiedKFold(3,shuffle=True,random_state=123).split(np.zeros(len(event)),event))


def fit_probe(x,y,task,event):
    """Each inner FIT estimates its own scale; no outer validation arguments."""
    candidates=[]
    for alpha in ALPHAS:
        scores=[];failures=[]
        for inner,(fit,held) in enumerate(inner_splits(event)):
            estimator=Ridge(alpha=alpha) if task=='regression' else CoxPHSurvivalAnalysis(alpha=alpha,n_iter=200,tol=1e-7)
            model=make_pipeline(StandardScaler(),estimator)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('error');model.fit(x[fit],y[fit])
                pred=model.predict(x[held])
                if not np.isfinite(pred).all():raise FloatingPointError('Nonfinite prediction')
                scores.append(-mean_squared_error(y[held],pred) if task=='regression' else concordance_index_censored(y[held]['event'],y[held]['time'],pred)[0])
            except (RuntimeWarning,ConvergenceWarning,ArithmeticError,np.linalg.LinAlgError) as exc:
                failures.append(dict(inner=inner,error=f'{type(exc).__name__}: {exc}'))
        candidates.append(dict(alpha=alpha,score=float(np.mean(scores)) if not failures else None,failures=failures))
    valid=sorted((r for r in candidates if r['score'] is not None),key=lambda row:(row['score'],row['alpha']),reverse=True)
    for best in valid:
        estimator=Ridge(alpha=best['alpha']) if task=='regression' else CoxPHSurvivalAnalysis(alpha=best['alpha'],n_iter=200,tol=1e-7)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error');model=make_pipeline(StandardScaler(),estimator).fit(x,y)
            if not np.isfinite(model.predict(x)).all():raise FloatingPointError('Nonfinite final prediction')
            return model,best['alpha'],candidates
        except (RuntimeWarning,ConvergenceWarning,ArithmeticError,np.linalg.LinAlgError) as exc:
            best['refit_failure']=f'{type(exc).__name__}: {exc}'
    raise RuntimeError(f'No valid probe within prespecified alpha grid: {candidates}')


def risk_source(cohort,fold,kind):
    folders={'pa':ROOT/'results/pact_v8/pathology'/PA,'ct':ROOT/'results/pact_v8/ct_radiomics'/CT,
             'fusion':ROOT/'results/pact_v8/pact_radiomics'/(BASE+'_pamtalignk2_w10')}
    frames=[]
    for split in ['train','val']:
        p=pd.read_csv(folders[kind]/f'fold_{fold}/{split}_predictions.csv',dtype={'case_id':str})
        if kind=='pa':p.case_id=p.case_id.map(cohort.set_index('pa_id').ct_id)
        p=p.set_index('case_id');ref=cohort.set_index('case_id').loc[p.index]
        assert p.index.is_unique and np.array_equal(p['dfs.status'],ref.event) and np.allclose(p['dfs.month'],ref.time)
        assert set(p.index)==set(cohort.loc[cohort.split.eq(fold) if split=='val' else cohort.split.ne(fold),'case_id'])
        frames.append(p.risk_score)
    return pd.concat(frames).loc[cohort.case_id].to_numpy()


def metrics(risk,part,training):
    risk=np.asarray(risk).reshape(-1);assert np.isfinite(risk).all()
    out=dict(cindex=float(concordance_index_censored(part.event.to_numpy(bool),part.time,risk)[0]))
    pp=pairs(risk,part.time,part.event)
    for label in ['EE','EC']:out[label]=float(pp.loc[pp.type.eq(label),'credit'].mean())
    yt=Surv.from_arrays(training.event.to_numpy(bool),training.time.to_numpy())
    yv=Surv.from_arrays(part.event.to_numpy(bool),part.time.to_numpy())
    for month in [36,60]:out[f'auc_{month}m']=float(cumulative_dynamic_auc(yt,yv,risk,[month])[0][0])
    return out


def zscore(r,train):
    sd=r[train].std();assert sd>1e-8
    return (r-r[train].mean())/sd


def collect_teacher(model,data,device):
    """Hooks capture the exact vectors consumed by the original fused head."""
    captured={};out={key:[] for key in ['pa','cross','risk','descriptors']}
    def fusion_hook(_,args):captured['cross'],captured['pa']=args
    def mha_hook(_,args):captured['q'],captured['k']=args[:2]
    hooks=[model.fusion.register_forward_pre_hook(fusion_hook),model.coattn.register_forward_pre_hook(mha_hook)]
    try:
        model.eval()
        with torch.no_grad():
            for ct,pa,_,_,_ in build_dataloader(data,np.arange(len(data)),batch_size=32,num_workers=0):
                result=model(ct.to(device),pa.to(device),return_attention=True)
                q,k=captured['q'],captured['k'];scores=q@k.transpose(1,2)
                loss=-scores.log_softmax(-1).topk(2,-1).values.sum(-1).mean(-1)
                cosine=F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(1,2)
                att=result[-1];entropy=-(att*att.clamp_min(1e-12).log()).sum(-1).mean(-1)/np.log(att.size(-1))
                desc=torch.stack([loss,cosine.mean((1,2)),cosine.max(-1).values.mean(-1),entropy],1)
                rebuilt=model.fusion(captured['cross'],captured['pa'])
                torch.testing.assert_close(rebuilt,result[0],atol=1e-6,rtol=1e-5)
                for key,val in [('risk',result[0]),('pa',captured['pa']),('cross',captured['cross']),('descriptors',desc)]:out[key].append(val.cpu().numpy())
    finally:
        for hook in hooks:hook.remove()
    return {key:np.concatenate(value) for key,value in out.items()}


def extract_teachers(cohort,features,fold,train,device):
    dest=PRIVATE/f'fold_{fold}';dest.mkdir(parents=True,exist_ok=True);extracted={}
    for name,tag in [('dot',BASE),('pamt',BASE+'_pamtalignk2_w10')]:
        cache=dest/f'{name}.npz'
        if cache.exists():extracted[name]=dict(np.load(cache));continue
        folder=ROOT/'checkpoints/pact_v8/pact_radiomics'/tag/f'fold_{fold}'
        config=yaml.safe_load((folder/'model_config.yaml').read_text())
        model=RadiomicsTeacher(**config).to(device)
        model.load_state_dict(torch.load(folder/'best_model.pth',map_location=device,weights_only=True))
        data=RadiomicsPaDataset(cohort,features,train)
        saved=joblib.load(folder/'preprocessor.joblib')
        np.testing.assert_allclose(data.preprocessor.transform(features),saved.transform(features),rtol=1e-6,atol=1e-6)
        value=collect_teacher(model,data,device);np.savez_compressed(cache,**value);extracted[name]=value
        if name=='pamt':np.testing.assert_allclose(value['risk'],risk_source(cohort,fold,'fusion'),rtol=1e-4,atol=1e-5)
        print(f'Fold{fold}: extracted {name} teacher',flush=True)
    return extracted


def temporal_features(cohort,bags,fold,train,device):
    """Replay test35 exactly, including evaluation DataLoader RNG consumption."""
    cache=PRIVATE/f'fold_{fold}/temporal.npz'
    if cache.exists():return dict(np.load(cache))
    from torch.utils.data import Dataset
    class Data(Dataset):
        def __len__(self):return len(cohort)
        def __getitem__(self,i):
            p=cohort.iloc[i];return bags[i],torch.tensor(p.event,dtype=torch.float32),torch.tensor(p.time,dtype=torch.float32),p.pa_id
    seed_everything(123);data=Data()
    model=Pa_Model(model_name='abmil',feature_dim=1280,abmil_dropout=.25,l2_normalize=False).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
    loader=build_dataloader(data,train,batch_size=1,shuffle=True,num_workers=0)
    ends=set(np.cumsum(cox_batch_sizes(len(train),32)).tolist());out={}
    for epoch in range(1,31):
        model.train();optimizer.zero_grad();rr=[];tt=[];ee=[]
        for pos,(x,e,t,_) in enumerate(loader,1):
            rr.append(model(x.to(device))[0]);ee.append(e.to(device));tt.append(t.to(device))
            if pos not in ends:continue
            loss=cox_loss(torch.cat(rr),torch.cat(tt),torch.cat(ee));assert torch.isfinite(loss)
            loss.backward();optimizer.step();optimizer.zero_grad();rr=[];tt=[];ee=[]
        if epoch not in [5,30]:continue
        values={key:[] for key in ['pool','post','risk']}
        with torch.random.fork_rng(devices=[0]),torch.no_grad():
            model.eval()
            for x,_,_,_ in build_dataloader(data,np.arange(len(data)),batch_size=32,num_workers=0):
                h=model.mil.compression(x.to(device));pool,_=model.mil.pool_attention(h,model.mil.attention(h))
                post=model.mil.post_compression(pool);r=model.mil.risk_head(post).squeeze(-1)
                for key,val in [('pool',pool),('post',post),('risk',r)]:values[key].append(val.cpu().numpy())
        for key,val in values.items():out[f'e{epoch}_{key}']=np.concatenate(val)
        # Exact replay is checked against the prior fixed-budget experiment.
        step=epoch*len(ends);source=ROOT/f'tests/35_pathology_early_steps/results/fold_{fold}/step_{step:04d}'
        old=pd.concat([pd.read_csv(source/f'{s}_predictions.csv',dtype={'case_id':str}) for s in ['train','val']]).set_index('case_id')
        np.testing.assert_allclose(out[f'e{epoch}_risk'],old.loc[cohort.pa_id].risk_score,rtol=1e-4,atol=2e-5)
        print(f'Fold{fold}: epoch{epoch} representation extracted and replay verified',flush=True)
    np.savez_compressed(cache,**out);return out


def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for frozen extraction and trajectory replay')
    torch.set_num_threads(1);device=torch.device('cuda:0');print(torch.cuda.get_device_name(0),flush=True)
    RESULT.mkdir(exist_ok=True);PRIVATE.mkdir(exist_ok=True)
    cohort=load_radiomics_cohort(COHORT);features=load_radiomics_features(FEATURE,cohort)
    assert len(cohort)==721 and int(cohort.event.sum())==251
    bags=[load_path_feature(p,1280) for p in cohort.pa_path]
    (RESULT/'config.json').write_text(json.dumps(dict(patients=721,events=251,folds=5,seed=123,alphas=ALPHAS,
        probe_selection='3 inner folds on outer training frozen features; not encoder cross-fitting',
        teacher_sources='existing outer-validation-selected dot/PAMT checkpoints; exploratory only',
        temporal_epochs=[5,30],initialization='new pathology diagnostic trajectory; no teacher/student initialization',
        transfer='CT413 Ridge to training-standardized PA/fusion risks, target MSE selection',
        alignment_descriptors=['pamt_loss','mean_cosine','max_cosine','attention_entropy']),indent=2))
    rows=[];recovery=[];selections=[];associations=[]
    if (RESULT/'fold_metrics.csv').exists():
        rows=pd.read_csv(RESULT/'fold_metrics.csv').to_dict('records')
        recovery=pd.read_csv(RESULT/'recovery.csv').to_dict('records')
        associations=pd.read_csv(RESULT/'alignment_descriptors.csv').to_dict('records')
        selections=json.loads((RESULT/'selections.json').read_text())
    finished={int(r['fold']) for r in rows}
    for f in finished:
        assert sum(r['fold']==f for r in rows)==50,'Incomplete saved fold; refuse resume'
    for fold,(train,val) in enumerate(cv_splits(cohort)):
        if fold in finished:
            print(f'Fold{fold}: retaining completed analysis',flush=True);continue
        training=cohort.iloc[train];y=Surv.from_arrays(training.event.to_numpy(bool),training.time.to_numpy())
        def record(study,name,risk,alpha=None):
            for split,idx in [('train',train),('val',val)]:rows.append(dict(study=study,model=name,fold=fold,split=split,alpha=alpha,**metrics(risk[idx],cohort.iloc[idx],training)))
            np.save(PRIVATE/f'fold_{fold}/{study}_{name}_risk.npy',risk)
        (PRIVATE/f'fold_{fold}').mkdir(exist_ok=True)
        ct=zscore(risk_source(cohort,fold,'ct'),train);record('transfer','ct_baseline',ct)
        for source in ['pa','fusion']:
            target=zscore(risk_source(cohort,fold,source),train)
            model,alpha,candidates=fit_probe(features.to_numpy()[train],target[train],'regression',training.event.to_numpy())
            pred=model.predict(features.to_numpy());record('transfer',source+'_source',target)
            record('transfer',source+'_ct_recovered',pred,alpha)
            record('transfer',source+'_recovered_plus_ct',.5*(zscore(pred,train)+ct),alpha)
            for split,idx in [('train',train),('val',val)]:recovery.append(dict(fold=fold,source=source,split=split,r2=r2_score(target[idx],pred[idx]),spearman=spearmanr(target[idx],pred[idx]).statistic,rmse=mean_squared_error(target[idx],pred[idx])**.5,alpha=alpha))
            selections.append(dict(fold=fold,study='transfer',model=source,candidates=candidates))
        teachers=extract_teachers(cohort,features,fold,train,device)
        for source,value in teachers.items():
            designs={'pa':value['pa'],'cross':value['cross'],'joint':np.column_stack([value['pa'],value['cross']]),'alignment':value['descriptors']}
            # Fixed teacher PA and standalone CT risks form a descriptive control.
            base=np.column_stack([risk_source(cohort,fold,'pa'),ct])
            designs.update(risks=base,risks_alignment=np.column_stack([base,value['descriptors']]))
            for key,x in designs.items():
                model,alpha,candidates=fit_probe(x[train],y,'cox',training.event.to_numpy());pred=model.predict(x)
                record('alignment',source+'_'+key,pred,alpha);selections.append(dict(fold=fold,study='alignment',model=source+'_'+key,candidates=candidates))
            for split,idx in [('train',train),('val',val)]:
                for column,name in enumerate(['pamt_loss','mean_cosine','max_cosine','attention_entropy']):
                    associations.append(dict(fold=fold,teacher=source,split=split,descriptor=name,mean=value['descriptors'][idx,column].mean(),risk_spearman=spearmanr(value['descriptors'][idx,column],value['risk'][idx]).statistic))
        temporal=temporal_features(cohort,bags,fold,train,device)
        for epoch in [5,30]:
            record('temporal',f'e{epoch}_head',temporal[f'e{epoch}_risk'])
            for feature in ['pool','post']:
                x=temporal[f'e{epoch}_{feature}'];model,alpha,candidates=fit_probe(x[train],y,'cox',training.event.to_numpy())
                record('temporal',f'e{epoch}_{feature}_probe',model.predict(x),alpha)
                selections.append(dict(fold=fold,study='temporal',model=f'e{epoch}_{feature}',candidates=candidates))
        pd.DataFrame(rows).to_csv(RESULT/'fold_metrics.csv',index=False)
        pd.DataFrame(recovery).to_csv(RESULT/'recovery.csv',index=False)
        pd.DataFrame(associations).to_csv(RESULT/'alignment_descriptors.csv',index=False)
        (RESULT/'selections.json').write_text(json.dumps(selections,indent=2))
        print(f'Fold{fold}: all three analyses complete',flush=True)
    pd.DataFrame(rows).groupby(['study','model','split'],as_index=False).mean(numeric_only=True).drop(columns=['fold']).to_csv(RESULT/'summary.csv',index=False)
    (RESULT/'completed.json').write_text(json.dumps(dict(folds=5,trajectory_fits=5,teacher_fits=0,student_fits=0)))


if __name__=='__main__':main()
