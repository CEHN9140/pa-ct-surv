import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import joblib
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from models import JointTeacher,gradient_cos
from dataset import load_radiomics_cohort,load_radiomics_features,radiomics_feature_groups,RadiomicsPaDataset,RadiomicsDataset,build_dataloader,cv_splits
from loss import cox_loss,risk_set_listwise_kd,mse_distill_loss
from model.radiomics import DeepSurv
from cox_utils import evaluate_survival
from utils import seed_everything,save_cv_results
COHORT=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv';FEATURE=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
PA='eagle_top25_virchow2_cls_raw_cv5_roi64_abmil_cox_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4'
CT='radiomics_deepsurv_dropout0.25_epochs30_bs32_lr1e-4_wd5e-4'
CROSS='eagle_top25_radiomics_crossattention_class_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4_pamtalignk2_w10'
ARMS=['joint_new','joint_aux','joint_residual']+[f'{source}_{mode}' for source in ['ct','pa','average','cross'] for mode in ['mse','kl']]


def targets(cohort,fold,source):
    """Normalize each source by same-fold training predictions, no validation labels."""
    frames={}
    for key,folder in [('ct',ROOT/'results/pact_v8/ct_radiomics'/CT),('pa',ROOT/'results/pact_v8/pathology'/PA),('cross',ROOT/'results/pact_v8/pact_radiomics'/CROSS)]:
        frame=pd.read_csv(folder/f'fold_{fold}/train_predictions.csv',dtype={'case_id':str})
        if key=='pa':frame.case_id=frame.case_id.map(cohort.set_index('pa_id').ct_id)
        frame=frame.set_index('case_id');expected=cohort[cohort.split!=fold].set_index('case_id')
        assert set(frame.index)==set(expected.index)
        frame=frame.loc[expected.index]
        assert np.array_equal(frame['dfs.status'],expected.event) and np.allclose(frame['dfs.month'],expected.time)
        r=frame.risk_score.to_numpy();sd=r.std()
        if sd<1e-8:raise ValueError('Degenerate target')
        frames[key]=pd.Series((r-r.mean())/sd,index=frame.index)
    value=(frames['pa']+frames['ct'])/2 if source=='average' else frames[source]
    return ((value-value.mean())/value.std(ddof=0)).to_dict()


def calibrated_predict(model,data,indices,device,refresh=False,train_indices=None):
    model.eval()
    def collect(idx):
        outputs=[]
        with torch.no_grad():
            for ct,pa,_,_,_ in build_dataloader(data,idx,batch_size=32,num_workers=0):
                out=model(ct.to(device),pa.to(device));outputs.append(torch.stack(out,1).cpu())
        return torch.cat(outputs)
    if refresh:
        raw=collect(train_indices)
        for key,column in [('pa',2),('ct',1)]:
            getattr(model,key+'_mean').copy_(raw[:,column].mean().to(device));getattr(model,key+'_sd').copy_(raw[:,column].std(unbiased=False).clamp_min(1e-3).to(device))
    return collect(indices)


def train_joint(model,data,train,val,args,device,checkpoint,aux):
    from sksurv.metrics import concordance_index_censored
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
    loader=build_dataloader(data,train,batch_size=32,shuffle=True,merge_tail=True,num_workers=0)
    best=-np.inf;wait=0;history=[];state=None
    for epoch in range(1,31):
        # Refresh calibration from training patients only, without consuming training RNG.
        with torch.random.fork_rng(devices=[0]):calibrated_predict(model,data,train,device,True,train)
        model.train();components=[]
        for ct,pa,e,t,_ in loader:
            r,rc,rp=model(ct.to(device),pa.to(device));e=e.to(device);t=t.to(device)
            fused=cox_loss(r,t,e);lc=cox_loss(rc,t,e);lp=cox_loss(rp,t,e);loss=fused+aux*(lc+lp)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite joint loss')
            optimizer.zero_grad();loss.backward();optimizer.step();components.append([float(fused.detach()),float(lc.detach()),float(lp.detach())])
        with torch.random.fork_rng(devices=[0]):
            out=calibrated_predict(model,data,val,device,True,train)
        part=data.samples.iloc[val];c=concordance_index_censored(part.event.to_numpy(bool),part.time,out[:,0].numpy())[0]
        history.append(dict(epoch=epoch,val_cindex=c,fused_cox=np.mean(components,0)[0],ct_cox=np.mean(components,0)[1],pa_cox=np.mean(components,0)[2]))
        print(f'Epoch{epoch} | Val C={c:.4f} | auxiliary={aux}',flush=True)
        if c>best:best=c;state={k:v.clone() for k,v in model.state_dict().items()};wait=0
        else:wait+=1
        if wait>=10:break
    model.load_state_dict(state);torch.save(state,checkpoint/'best_model.pth');pd.DataFrame(history).to_csv(checkpoint/'epoch_components.csv',index=False)
    return model


def student_train(model,train_loader,val_loader,optimizer,args,device,fold,checkpoint_dir,teacher_risks=None):
    import ct_train
    records=[];params=tuple(model.parameters())
    def monitor(student,teacher,time,event,temperature=8.,mode='kl'):
        kd=mse_distill_loss(student,teacher) if mode=='mse' else risk_set_listwise_kd(student,teacher,time,event,temperature)
        cox=cox_loss(student,time,event)
        a=torch.autograd.grad(cox,params,retain_graph=True,allow_unused=True);b=torch.autograd.grad(kd,params,retain_graph=True,allow_unused=True)
        dot=gradient_cos(a,b)
        records.append(dict(update=len(records)+1,cosine=dot,conflict=int(dot<0) if np.isfinite(dot) else np.nan,
            cox_norm=float(torch.stack([g.detach().square().sum() for g in a if g is not None]).sum().sqrt()),
            kd_norm=float(torch.stack([g.detach().square().sum() for g in b if g is not None]).sum().sqrt())))
        return kd
    if args.distill_mode=='mse':
        # Main trainer MSE signature omits time/event; capture labels with a loader wrapper.
        class Capture:
            def __len__(self):return len(train_loader)
            def __iter__(self):
                for batch in train_loader:
                    context['event'],context['time']=batch[1].to(device),batch[2].to(device);yield batch
        context={};wrapped=Capture()
        with patch.object(ct_train,'mse_distill_loss',lambda s,t:monitor(s,t,context['time'],context['event'],mode='mse')):
            trained=ct_train.train_ct(model,wrapped,val_loader,optimizer,args,device,fold,checkpoint_dir,teacher_risks)
    else:
        with patch.object(ct_train,'risk_set_listwise_kd',monitor):trained=ct_train.train_ct(model,train_loader,val_loader,optimizer,args,device,fold,checkpoint_dir,teacher_risks)
    frame=pd.DataFrame(records);frame['stage']=pd.cut(frame['update'],bins=[0,max(len(frame)/3,1),max(2*len(frame)/3,2),max(len(frame),3)],labels=['early','middle','late'],include_lowest=True)
    frame.to_csv(checkpoint_dir/'gradient_conflicts.csv',index=False)
    return trained


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS,required=True);arm=parser.parse_args().arm
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    result=HERE/'results'/arm;ck=HERE/'checkpoints'/arm;log=HERE/'logs'/f'{arm}.log';log.parent.mkdir(exist_ok=True)
    if result.exists() or log.exists():raise FileExistsError(arm)
    result.mkdir(parents=True);ck.mkdir(parents=True)
    with log.open('x',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        torch.set_num_threads(1);device=torch.device('cuda:0');cohort=load_radiomics_cohort(COHORT);features=load_radiomics_features(FEATURE,cohort)
        args=SimpleNamespace(num_epochs=30,patience=10,lr=1e-4,weight_decay=5e-4,batch_size=32,dropout=.25,seed=123,survival_loss='cox',alpha_kd=10.,kd_temperature=8.,distill_mode='mse' if arm.endswith('_mse') else 'listwise_kd')
        (result/'run_config.json').write_text(json.dumps(dict(vars(args),arm=arm,initialization='new downstream modules; no trained unimodal initialization',teacher_targets='training-prediction mean0 SD1, one source per condition',joint_calibration='training patients only, refreshed per epoch',protocol='v8 saved5folds, validation chooses epoch'),indent=2))
        rows=[]
        for fold,(train,val) in enumerate(cv_splits(cohort)):
            seed_everything(123);dest=result/f'fold_{fold}';dest.mkdir();checkpoint=ck/f'fold_{fold}';checkpoint.mkdir()
            joint=arm.startswith('joint_');data=(RadiomicsPaDataset if joint else RadiomicsDataset)(cohort,features,train)
            joblib.dump(data.preprocessor,checkpoint/'preprocessor.joblib')
            (checkpoint/'model_config.json').write_text(json.dumps(dict(input_dim=features.shape[1],feature_groups=radiomics_feature_groups(features.columns.tolist(),'class') if joint else None,residual=arm=='joint_residual',dropout=.25)))
            tr=build_dataloader(data,train,batch_size=32,shuffle=True,merge_tail=True,num_workers=0)
            te=build_dataloader(data,train,batch_size=32,num_workers=0);va=build_dataloader(data,val,batch_size=32,num_workers=0)
            if joint:
                model=JointTeacher(features.shape[1],radiomics_feature_groups(features.columns.tolist(),'class'),residual=arm=='joint_residual').to(device)
                model=train_joint(model,data,train,val,args,device,checkpoint,.3 if arm=='joint_aux' else 0.)
                train_out=calibrated_predict(model,data,train,device);val_out=calibrated_predict(model,data,val,device)
                for split,idx,out in [('train',train,train_out),('val',val,val_out)]:
                    for branch,column in [('ct',1),('pa',2)]:
                        part=cohort.iloc[idx];pd.DataFrame({'case_id':part.case_id,'dfs.status':part.event,'dfs.month':part.time,'risk_score':out[:,column].numpy()}).to_csv(dest/f'{branch}_{split}_predictions.csv',index=False)
            else:
                model=DeepSurv(features.shape[1],dropout=.25).to(device)
                model=student_train(model,tr,va,torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4),args,device,fold,checkpoint,targets(cohort,fold,arm.split('_')[0]))
            metrics=evaluate_survival(model,te,va,device,save_dir=dest);rows.append(dict(fold=fold,**metrics))
        save_cv_results(rows,result);(result/'completed.json').write_text(json.dumps(dict(folds=5,arm=arm,patients=721)))


if __name__=='__main__':main()
