"""Strict train-only crossfit: internal selection, new refit, held prediction."""
import time,torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored
from protocol import *
from dataset import cox_batch_sizes
from model.abmil_cox import ABMIL
from model.radiomics import DeepSurv
from loss import cox_loss
from utils import seed_everything


def predict(model,kind,ct,bags,indices):
    model.eval()
    with torch.no_grad():
        return np.concatenate([forward(model,kind,ct,bags,indices[i:i+32]).cpu().numpy().reshape(-1)
                               for i in range(0,len(indices),32)])


def forward(model,kind,ct,bags,indices):
    if kind=='pa':return model(torch.stack([bags[i] for i in indices]).cuda())[0]
    return model(ct[indices].cuda())


def fit_reference(kind,c,x,bags,train,stop,dest,epochs=30):
    dest.mkdir(parents=True);seed_everything(123)
    scale=StandardScaler().fit(x.iloc[train]);ct=torch.tensor(scale.transform(x),dtype=torch.float32)
    model=(ABMIL(in_dim=1280,dropout=.25) if kind=='pa' else DeepSurv(x.shape[1],.25)).cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
    best=-np.inf;selected=0;state=None;wait=0;log=[]
    for epoch in range(1,epochs+1):
        model.train();order=np.random.default_rng(123+epoch).permutation(train);pos=0;losses=[]
        for size in cox_batch_sizes(len(train),32):
            ids=order[pos:pos+size];pos+=size;optimizer.zero_grad()
            r=torch.cat([forward(model,kind,ct,bags,np.asarray([i])).reshape(-1) for i in ids])
            part=c.iloc[ids];loss=cox_loss(r,torch.tensor(part.time.to_numpy(),dtype=torch.float32,device='cuda'),
                                       torch.tensor(part.event.to_numpy(),device='cuda'))
            if not torch.isfinite(loss):raise FloatingPointError('Reference loss')
            loss.backward();optimizer.step();losses.append(float(loss.detach()))
        row=dict(epoch=epoch,batch_cox=float(np.mean(losses)))
        if stop is not None:
            r=predict(model,kind,ct,bags,stop)
            value=float(concordance_index_censored(c.iloc[stop].event.astype(bool),c.iloc[stop].time,r)[0])
            row['stop_cindex']=value
            if value>best:
                best=value;selected=epoch;wait=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:wait+=1
        else:selected=epoch
        log.append(row)
        if stop is not None and wait>=10:break
    if state is not None:model.load_state_dict(state)
    pd.DataFrame(log).to_csv(dest/'epochs.csv',index=False)
    torch.save(model.state_dict(),dest/'model.pth')
    dump(dest/'complete.json',dict(device='cuda',kind=kind,selected_epoch=selected,trained_epochs=len(log)))
    return model,ct,scale,selected


def build_references(fold,c,x,data):
    pool=np.flatnonzero(c.split.ne(fold));outer=np.flatnonzero(c.split.eq(fold))
    r=np.full((len(c),2),np.nan,dtype=np.float64);parts=np.full(len(c),-1,dtype=int);proof=[];summary=[]
    for inner,(train_local,held_local) in enumerate(StratifiedKFold(3,shuffle=True,random_state=123).split(pool,c.iloc[pool].event)):
        comp=pool[train_local];held=pool[held_local]
        fit,stop=train_test_split(comp,test_size=.2,random_state=123,stratify=c.iloc[comp].event)
        assert not(set(held)&(set(fit)|set(stop)|set(comp)))
        assert not(set(outer)&(set(comp)|set(held)))
        parts[held]=inner
        proof.append(dict(inner=inner,refit=comp.tolist(),held=held.tolist(),fit=fit.tolist(),stop=stop.tolist()))
        for column,kind in enumerate(['pa','ct']):
            dest=HERE/'reference_models'/f'fold_{fold}'/f'inner_{inner}'/kind
            m,ct,scale,selected=fit_reference(kind,c,x,data.path_features,fit,stop,dest/'select')
            del m;torch.cuda.empty_cache()
            m,ct,scale,_=fit_reference(kind,c,x,data.path_features,comp,None,dest/'refit',epochs=selected)
            calibration=predict(m,kind,ct,data.path_features,comp);mu=float(calibration.mean());sd=float(calibration.std())
            if sd<1e-8:raise ValueError('Degenerate reference scale')
            pred=predict(m,kind,ct,data.path_features,held)
            r[held,column]=(pred-mu)/sd
            audit=dict(outer_fold=fold,inner=inner,kind=kind,selected_epoch=selected,calibration_mean=mu,
                       calibration_sd=sd,fit_count=len(fit),stop_count=len(stop),refit_count=len(comp),held_count=len(held),
                       held_cindex=float(concordance_index_censored(c.iloc[held].event.astype(bool),c.iloc[held].time,pred)[0]),
                       held_excluded_from_fit_selection_and_scaling=True,device='cuda')
            dump(dest/'calibration.json',audit);summary.append(audit)
            print('REFERENCE COMPLETE',fold,inner,kind,'epochs',selected,flush=True)
            del m;torch.cuda.empty_cache()
    assert np.isfinite(r[pool]).all() and np.isnan(r[outer]).all() and (parts[outer]==-1).all()
    private=HERE/'private/references';private.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(private/f'fold_{fold}.npz',risks=r,parts=parts,case_ids=c.case_id.to_numpy(dtype=str))
    dump(private/f'fold_{fold}_splits.json',dict(outer_train=pool.tolist(),outer_val=outer.tolist(),parts=proof))
    out=HERE/'reference_audits';out.mkdir(exist_ok=True)
    pd.DataFrame(summary).to_csv(out/f'fold_{fold}.csv',index=False)
    return r,parts
