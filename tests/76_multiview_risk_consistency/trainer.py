"""Matched two-view training budgets for augmentation and consistency arms."""
import numpy as np,pandas as pd,torch
from sksurv.metrics import concordance_index_censored
from dataset import cox_batch_sizes
from loss.survival_loss import cox_loss
from models import sample_subbag
from objective import multiview_loss

def train_pact(model,train_loader,val_loader,optimizer,args,device,fold,checkpoint_dir):
    best=-np.inf;best_state=None;wait=0;steps=[];epochs=[]
    batch_ends=set(np.cumsum(cox_batch_sizes(len(train_loader),args.cox_batch_size)).tolist())
    generator=torch.Generator(device='cpu').manual_seed(10000+args.seed+fold)
    weight=args.consistency_weight
    for epoch in range(1,args.num_epochs+1):
        model.train();optimizer.zero_grad();rf=[];rm=[];af=[];am=[];times=[];events=[]
        all_r=[];all_t=[];all_e=[];epoch_steps=[]
        for index,(ct,pa,event,time,_) in enumerate(train_loader,1):
            ct,pa=ct.to(device),pa.to(device)
            subbag,_=sample_subbag(pa,generator,keep=20)
            full=model(ct,pa);masked=model(ct,subbag)
            rf.append(full[0]);rm.append(masked[0]);af.append(full[-1]);am.append(masked[-1])
            times.append(time.to(device));events.append(event.to(device))
            all_r.extend(full[0].detach().cpu().tolist());all_t.extend(time.tolist());all_e.extend(event.tolist())
            if index in batch_ends:
                full_r,mask_r,t,e=torch.cat(rf),torch.cat(rm),torch.cat(times),torch.cat(events)
                loss,parts=multiview_loss(full_r,mask_r,t,e,torch.stack(af).mean(),torch.stack(am).mean(),weight)
                if not torch.isfinite(loss):raise FloatingPointError((epoch,index))
                gc=torch.autograd.grad(parts['cox'],(full_r,mask_r),retain_graph=True)
                gs=torch.autograd.grad(parts['consistency'],(full_r,mask_r),retain_graph=True)
                norm=lambda grads:float(torch.stack([g.detach().square().sum() for g in grads]).sum().sqrt())
                row=dict(epoch=epoch,optimizer_step=len(steps)+1,patients=len(t),events=int(e.sum()),
                    total=float(loss.detach()),**{k:float(v.detach()) for k,v in parts.items()},
                    cox_risk_gradient_norm=norm(gc),consistency_risk_gradient_norm=norm(gs),
                    weighted_consistency_risk_gradient_norm=weight*norm(gs))
                steps.append(row);epoch_steps.append(row)
                loss.backward();optimizer.step();optimizer.zero_grad()
                rf=[];rm=[];af=[];am=[];times=[];events=[]
        model.eval();r=[];t=[];e=[];align=[]
        with torch.no_grad():
            for ct,pa,event,time,_ in val_loader:
                out=model(ct.to(device),pa.to(device));r.extend(out[0].cpu().tolist())
                t.extend(time.tolist());e.extend(event.tolist());align.append((float(out[-1]),len(time)))
        ci=float(concordance_index_censored(np.asarray(e,bool),np.asarray(t,dtype=np.float32),np.asarray(r,dtype=np.float32))[0])
        train_ci=float(concordance_index_censored(np.asarray(all_e,bool),np.asarray(all_t,dtype=np.float32),np.asarray(all_r,dtype=np.float32))[0])
        val_cox=float(cox_loss(torch.tensor(r,device=device),torch.tensor(t,device=device),torch.tensor(e,device=device)))
        row=dict(epoch=epoch,train_online_full_cindex=train_ci,val_full_cindex=ci,val_full_cox=val_cox,
            val_full_pamt=sum(a*n for a,n in align)/len(t),
            **{f'train_{k}':float(np.mean([s[k] for s in epoch_steps])) for k in ('total','cox','cox_full','cox_masked','pamt','consistency')})
        epochs.append(row);pd.DataFrame(epochs).to_csv(checkpoint_dir/'epoch_multiview.csv',index=False)
        pd.DataFrame(steps).to_csv(checkpoint_dir/'gradient_steps.csv',index=False)
        print(f"Epoch {epoch}/{args.num_epochs} | Train Loss {row['train_total']:.4f} | Cox {row['train_cox']:.4f} | PAMT {row['train_pamt']:.4f} | Cons {row['train_consistency']:.4f} | Train online C {train_ci:.4f} | Val full C {ci:.4f}",flush=True)
        if ci>best:
            best=ci;best_state={k:v.clone() for k,v in model.state_dict().items()}
            torch.save(model.state_dict(),checkpoint_dir/'best_model.pth');wait=0
        else:wait+=1
        if args.patience>0 and wait>=args.patience:break
    model.load_state_dict(best_state);return model
