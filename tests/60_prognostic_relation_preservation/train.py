"""One GPU fold worker: strict OOF references, then four fresh matched teachers."""
import argparse,time
import joblib,torch
from sksurv.metrics import concordance_index_censored
from protocol import *
from network import build_teacher
from relations import relation_loss
from references import build_references
from dataset import RadiomicsPaDataset,build_dataloader,cox_batch_sizes
from cox_utils import evaluate_survival
from loss import cox_loss
from utils import seed_everything


def train_teacher(model,train,val,cfg,r,parts,lookup,out,ck):
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    ends=set(np.cumsum(cox_batch_sizes(len(train),32)).tolist());best=-np.inf;state=None;wait=0;rows=[]
    for epoch in range(1,31):
        model.train();optimizer.zero_grad();pending=[];losses=[];auxes=[];cox=[];pair_counts=[]
        for index,(ct,pa,event,tm,case_ids) in enumerate(train,1):
            outputs=model(ct.cuda(),pa.cuda())
            pending.append((outputs,tm.cuda(),event.cuda(),[lookup[k] for k in case_ids]))
            if index not in ends:continue
            fused,ct_risk,pa_risk=[torch.cat([p[0][k] for p in pending]) for k in range(3)]
            times=torch.cat([p[1] for p in pending]);events=torch.cat([p[2] for p in pending])
            ids=np.concatenate([p[3] for p in pending]);pending=[]
            loss_cox=cox_loss(fused,times,events)
            # Preserve Test58 optimizer paths for unused auxiliary risk-head parameters.
            total=loss_cox+0.*cox_loss(ct_risk,times,events)+0.*cox_loss(pa_risk,times,events)
            auxiliary=fused.sum()*0.;count=0
            if cfg['arm']!='A':
                auxiliary,count=relation_loss(fused,times,events,torch.tensor(r[ids],dtype=fused.dtype,device='cuda'),
                    torch.tensor(parts[ids],device='cuda'),cfg['arm'],cfg['margin_cap'])
                total=total+cfg['auxiliary_weight']*auxiliary
            if not torch.isfinite(total):raise FloatingPointError('Nonfinite fused objective')
            total.backward();optimizer.step();optimizer.zero_grad()
            losses.append(float(total.detach()));cox.append(float(loss_cox.detach()));auxes.append(float(auxiliary.detach()));pair_counts.append(count)
        assert not pending
        model.eval();risks=[];times=[];events=[]
        with torch.no_grad():
            for ct,pa,e,t,_ in val:
                risks.extend(model(ct.cuda(),pa.cuda())[0].cpu().numpy());times.extend(t.numpy());events.extend(e.numpy())
        value=float(concordance_index_censored(np.asarray(events,bool),np.asarray(times),np.asarray(risks))[0])
        val_loss=float(cox_loss(torch.tensor(risks,device='cuda'),torch.tensor(times,device='cuda'),torch.tensor(events,device='cuda')))
        row=dict(epoch=epoch,train_total_loss=float(np.mean(losses)),train_cox=float(np.mean(cox)),
                 train_auxiliary=float(np.mean(auxes)),auxiliary_pairs=int(np.sum(pair_counts)),val_cindex=value,val_cox=val_loss)
        rows.append(row);pd.DataFrame(rows).to_csv(out/'epochs.csv',index=False);print(cfg['arm'],row,flush=True)
        if value>best:
            best=value;selected=epoch;wait=0;state={k:v.detach().clone() for k,v in model.state_dict().items()}
            torch.save(model.state_dict(),ck/'best_model.pth')
        else:wait+=1
        if wait>=10:break
    model.load_state_dict(state)
    return model,selected


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,choices=range(5),required=True);a=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);fold=a.fold;c,x,groups=inputs()
    tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));data=RadiomicsPaDataset(c,x,tr)
    lookup={k:i for i,k in enumerate(c.case_id)}
    print('GPU',torch.cuda.get_device_name(),'fold',fold,flush=True)
    r,parts=build_references(fold,c,x,data)
    for arm in ['A','B','C','D']:
        seed_everything(123);cfg=config(arm)
        out=HERE/'results'/arm/f'fold_{fold}';ck=HERE/'checkpoints'/arm/f'fold_{fold}'
        out.mkdir(parents=True);ck.mkdir(parents=True)
        train=build_dataloader(data,tr,batch_size=1,shuffle=True,num_workers=0)
        train_eval=build_dataloader(data,tr,batch_size=32,num_workers=0);val=build_dataloader(data,va,batch_size=32,num_workers=0)
        model=build_teacher(x.shape[1],groups).cuda();print('START TEACHER',arm,fold,flush=True)
        dump(ck/'config.json',cfg);joblib.dump(data.preprocessor,ck/'preprocessor.joblib')
        model,selected=train_teacher(model,train,val,cfg,r,parts,lookup,out,ck)
        metrics=evaluate_survival(model,train_eval,val,torch.device('cuda'),save_dir=out)
        dump(out/'metrics.json',dict(arm=arm,fold=fold,selected_epoch=selected,**metrics))
        dump(out/'completed.json',dict(device='cuda',arm=arm,fold=fold,selected_epoch=selected))
        print('COMPLETE TEACHER',arm,fold,metrics['val_cindex'],flush=True)
        del model;torch.cuda.empty_cache()
    dump(HERE/'completed'/f'fold_{fold}.json',dict(complete=True,device='cuda',new_reference_fits=12,new_teacher_fits=4))


if __name__=='__main__':main()
