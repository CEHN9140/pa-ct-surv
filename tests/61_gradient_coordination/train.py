"""Six matched fresh arms per fold; no model is initialized from a baseline."""
import argparse
import joblib,torch
from sksurv.metrics import concordance_index_censored
from protocol import *
from network import Teacher,RiskView
from gradients import step
from dataset import RadiomicsPaDataset,build_dataloader,cox_batch_sizes
from cox_utils import evaluate_survival
from loss import cox_loss
from utils import seed_everything


def fit(model,train,val,cfg,out,ck):
    arm=cfg['arm'];optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
    ends=set(np.cumsum(cox_batch_sizes(len(train),32)).tolist());best=-np.inf;wait=0;state=None;rows=[];diagnostics=[];global_step=0
    for epoch in range(1,31):
        model.train();optimizer.zero_grad();pending=[];losses=[]
        for index,(ct,pa,e,t,_) in enumerate(train,1):
            pending.append((model(ct.cuda(),pa.cuda()),t.cuda(),e.cuda()))
            if index not in ends:continue
            outputs=[torch.cat([p[0][k] for p in pending]) for k in range(3)]
            time=torch.cat([p[1] for p in pending]);event=torch.cat([p[2] for p in pending]);pending=[]
            lf,lc,lp=[cox_loss(r,time,event) for r in outputs]
            if not all(torch.isfinite(v) for v in [lf,lc,lp]):raise FloatingPointError('Nonfinite loss')
            global_step+=1
            if arm in ['P_only','CT_only']:
                objective=lp if arm=='P_only' else lc;objective.backward();optimizer.step()
            else:
                stats=step(model,optimizer,(lf,lp,lc),arm)
                diagnostics.extend(dict(arm=arm,epoch=epoch,step=global_step,batch_size=len(time),events=int(event.sum()),**v) for v in stats)
                objective=lf if arm=='A' else lf+lp+lc
            losses.append([float(lf.detach()),float(lp.detach()),float(lc.detach()),float(objective.detach())])
            optimizer.zero_grad()
        assert not pending
        model.eval();risks=[[],[],[]];times=[];events=[]
        with torch.no_grad():
            for ct,pa,e,t,_ in val:
                output=model(ct.cuda(),pa.cuda())
                for k in range(3):risks[k].extend(output[k].cpu().numpy())
                times.extend(t.numpy());events.extend(e.numpy())
        cindex=[float(concordance_index_censored(np.asarray(events,bool),np.asarray(times),np.asarray(r))[0]) for r in risks]
        selector=2 if arm=='P_only' else 1 if arm=='CT_only' else 0
        value=cindex[selector];avg=np.mean(losses,axis=0)
        row=dict(epoch=epoch,train_fused_cox=float(avg[0]),train_pa_cox=float(avg[1]),train_ct_cox=float(avg[2]),
                 diagnostic_loss_sum=float(avg[3]),val_fused_cindex=cindex[0],val_ct_head_cindex=cindex[1],val_pa_head_cindex=cindex[2],selection_cindex=value)
        rows.append(row);pd.DataFrame(rows).to_csv(out/'epochs.csv',index=False)
        print(arm,row,flush=True)
        if value>best:
            best=value;selected=epoch;wait=0;state={k:v.detach().clone() for k,v in model.state_dict().items()}
            torch.save(model.state_dict(),ck/'best_model.pth')
        else:wait+=1
        if wait>=10:break
    model.load_state_dict(state)
    if diagnostics:
        folder=HERE/'private/gradients'/arm;folder.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(diagnostics).to_csv(folder/f'fold_{cfg["fold"]}.csv',index=False)
    return model,selected


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,choices=range(5),required=True);a=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('GPU required; CPU fallback forbidden')
    torch.set_num_threads(1);fold=a.fold;c,x,groups=inputs();tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold))
    data=RadiomicsPaDataset(c,x,tr)
    for arm in ['A','B','C','D','P_only','CT_only']:
        seed_everything(123);cfg=dict(config(arm),fold=fold)
        out=HERE/'results'/arm/f'fold_{fold}';ck=HERE/'checkpoints'/arm/f'fold_{fold}'
        out.mkdir(parents=True);ck.mkdir(parents=True)
        train=build_dataloader(data,tr,batch_size=1,shuffle=True,num_workers=0)
        train_eval=build_dataloader(data,tr,batch_size=32,num_workers=0);val=build_dataloader(data,va,batch_size=32,num_workers=0)
        model=Teacher(x.shape[1],groups).cuda();dump(ck/'config.json',cfg);joblib.dump(data.preprocessor,ck/'preprocessor.joblib')
        print('START',arm,fold,torch.cuda.get_device_name(),flush=True)
        model,selected=fit(model,train,val,cfg,out,ck)
        outputs=[('fused',0),('ct',1),('pa',2)] if arm in ['A','B','C','D'] else [('pa',2)] if arm=='P_only' else [('ct',1)]
        for label,k in outputs:
            dest=out/label
            metrics=evaluate_survival(RiskView(model,k),train_eval,val,torch.device('cuda'),save_dir=dest)
            dump(dest/'metrics.json',dict(arm=arm,fold=fold,output=label,selected_epoch=selected,**metrics))
        dump(out/'completed.json',dict(device='cuda',arm=arm,fold=fold,selected_epoch=selected))
        print('COMPLETE',arm,fold,selected,flush=True)
        del model;torch.cuda.empty_cache()
    dump(HERE/'completed'/f'fold_{fold}.json',dict(complete=True,device='cuda',fits=6))


if __name__=='__main__':main()
