"""Same Cox+PAMT learning; separate STOP selection from validation-free refitting."""
import hashlib
import numpy as np,pandas as pd,torch
from sksurv.metrics import concordance_index_censored
from dataset import cox_batch_sizes
from loss.survival_loss import cox_loss
from protocol import dump

def state_digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def train_epoch(model,loader,optimizer,device):
    model.train();optimizer.zero_grad();ends=set(np.cumsum(cox_batch_sizes(len(loader),32)).tolist())
    risks=[];align=[];times=[];events=[];losses=[];cox=[];pamt=[];rall=[];tall=[];eall=[]
    for index,(ct,pa,e,t,_) in enumerate(loader,1):
        out=model(ct.to(device),pa.to(device));risks.append(out[0]);align.append(out[-1])
        times.append(t.to(device));events.append(e.to(device))
        rall.extend(out[0].detach().cpu().tolist());tall.extend(t.tolist());eall.extend(e.tolist())
        if index in ends:
            lc=cox_loss(torch.cat(risks),torch.cat(times),torch.cat(events));la=torch.stack(align).mean();loss=lc+.1*la
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training objective')
            loss.backward();optimizer.step();optimizer.zero_grad()
            losses.append(float(loss.detach()));cox.append(float(lc.detach()));pamt.append(float(la.detach()))
            risks=[];align=[];times=[];events=[]
    ci=concordance_index_censored(np.asarray(eall,bool),np.asarray(tall,np.float32),np.asarray(rall,np.float32))[0]
    return dict(train_loss=float(np.mean(losses)),train_cox=float(np.mean(cox)),train_pamt=float(np.mean(pamt)),
        train_online_cindex=float(ci),optimizer_updates=len(losses))

def evaluate_ci(model,loader,device):
    model.eval();r=[];t=[];e=[]
    with torch.no_grad():
        for ct,pa,ev,tm,_ in loader:
            r.extend(model(ct.to(device),pa.to(device))[0].cpu().tolist());t.extend(tm.tolist());e.extend(ev.tolist())
    return float(concordance_index_censored(np.asarray(e,bool),np.asarray(t,np.float32),np.asarray(r,np.float32))[0])

def select_epochs(model,train_loader,stop_loader,optimizer,device,checkpoint_dir,max_epochs=30,patience=10):
    rows=[];best=-np.inf;wait=0;best_state=None;selected=None
    for epoch in range(1,max_epochs+1):
        row=dict(epoch=epoch,**train_epoch(model,train_loader,optimizer,device));ci=evaluate_ci(model,stop_loader,device)
        row['stop_cindex']=ci;rows.append(row);pd.DataFrame(rows).to_csv(checkpoint_dir/'epoch_selection.csv',index=False)
        print(f'Inner epoch {epoch}/{max_epochs} | Train C {row["train_online_cindex"]:.4f} | STOP C {ci:.6f}',flush=True)
        if ci>best:
            best=ci;selected=epoch;wait=0;best_state={k:v.clone() for k,v in model.state_dict().items()}
            torch.save(model.state_dict(),checkpoint_dir/'best_model.pth')
        else:wait+=1
        if patience>0 and wait>=patience:break
    model.load_state_dict(best_state)
    result=dict(selected_epoch=selected,selection_cindex=best,epochs_run=len(rows),selection='inner STOP only; first best')
    dump(checkpoint_dir/'selection.json',result);return result

def refit_fixed_epochs(model,train_loader,optimizer,device,checkpoint_dir,epochs):
    # No validation loader or validation-based selection exists in this interface.
    rows=[]
    for epoch in range(1,epochs+1):
        row=dict(epoch=epoch,**train_epoch(model,train_loader,optimizer,device));rows.append(row)
        pd.DataFrame(rows).to_csv(checkpoint_dir/'epoch_refit.csv',index=False)
        print(f'Outer fixed epoch {epoch}/{epochs} | Train online C {row["train_online_cindex"]:.4f}',flush=True)
    torch.save(model.state_dict(),checkpoint_dir/'best_model.pth')
    dump(checkpoint_dir/'selection.json',dict(selected_epoch=epochs,epochs_run=epochs,selection='fixed inner-selected epoch; final only',outer_val_access_during_refit=False))
