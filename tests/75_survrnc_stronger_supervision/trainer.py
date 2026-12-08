"""Local copy of pact_train.train_pact with patient-feature SurvRNC accumulation.
Main trainer remains unchanged. See SOURCE_REVIEW.md for loss adaptation.
"""
from functools import partial
import numpy as np,pandas as pd,torch
from sksurv.metrics import concordance_index_censored
from loss import survival_loss
from dataset import cox_batch_sizes
from survrnc import SurvRNCLoss

def partition_rnc(fn,z,t,e,device):
    t=torch.as_tensor(t,device=device,dtype=z.dtype);e=torch.as_tensor(e,device=device)
    start=0;values=[];skipped=0
    with torch.no_grad():
        for size in cox_batch_sizes(len(z),32):
            v=fn(z[start:start+size],t[start:start+size],e[start:start+size])
            values.append(float(v));skipped+=int(fn.last_counts['valid_anchors']==0);start+=size
    return float(np.mean(values)) if values else 0.,skipped

def train_pact(model, train_loader, val_loader, optimizer, args, device, fold,
               checkpoint_dir, train_eval_loader):
    rnc_fn=SurvRNCLoss(temperature=2.,uncertain_weight=.5)
    beta=getattr(args,'rnc_weight',0.)
    step_rows=[];epoch_rows=[]
    best_cindex = -np.inf
    best_state = None
    cox_batch_size = getattr(args, "cox_batch_size", 64)
    batch_sizes = cox_batch_sizes(len(train_loader), cox_batch_size)
    batch_ends = set(np.cumsum(batch_sizes).tolist())
    wait = 0
    loss_type = getattr(args, "survival_loss", "cox")
    criterion = partial(survival_loss, loss_type=loss_type,
                        rank_weight=getattr(args, "rank_weight", 1.0))
    loss_label = "Cox" if loss_type == "cox" else "Cox+Rank"
    alignment_weight = getattr(args, 'alignment_weight', 0.)
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        losses, losses_fused, losses_ct, losses_pa = [], [], [], []
        risks_fused, risks_ct, risks_pa = [], [], []
        times, events = [], []
        group_alignment, losses_alignment = [], []
        group_features=[];losses_rnc=[]
        train_risks_fused_np, train_times_np, train_events_np = [], [], []

        for patient_index, batch in enumerate(train_loader, start=1):
            ct, pa, event, time, _ = batch
            ct = ct.to(device)
            pa = pa.to(device)
            output = model(ct, pa)
            risk_fused, risk_ct, risk_pa = output[:3]
            group_features.append(output[3])
            if alignment_weight:
                group_alignment.append(output[-1])
            train_risks_fused_np.extend(
                risk_fused.detach().cpu().numpy().reshape(-1).tolist()
            )
            train_times_np.extend(time.numpy().reshape(-1).tolist())
            train_events_np.extend(
                event.numpy().reshape(-1).astype(int).tolist()
            )
            risks_fused.append(risk_fused)
            risks_ct.append(risk_ct)
            risks_pa.append(risk_pa)
            times.append(time.to(device))
            events.append(event.to(device))

            if patient_index in batch_ends:
                cat_fused = torch.cat(risks_fused)
                cat_ct = torch.cat(risks_ct)
                cat_pa = torch.cat(risks_pa)
                cat_times = torch.cat(times)
                cat_events = torch.cat(events)
                loss_fused = criterion(cat_fused, cat_times, cat_events)
                loss_ct = criterion(cat_ct, cat_times, cat_events)
                loss_pa = criterion(cat_pa, cat_times, cat_events)
                loss = loss_fused + args.lambda_ct * loss_ct + args.lambda_pa * loss_pa
                if alignment_weight:
                    alignment = torch.stack(group_alignment).mean()
                    loss = loss + alignment_weight * alignment
                    losses_alignment.append(float(alignment.detach().cpu()))
                    group_alignment = []
                loss_rnc=rnc_fn(torch.cat(group_features,dim=0),cat_times,cat_events)
                if beta:loss=loss+beta*loss_rnc
                # Measure loss gradients on the SAME patient feature tensors, before
                # any optimizer update, without detaching the training feature graph.
                gc=torch.autograd.grad(loss_fused,group_features,retain_graph=True,allow_unused=True)
                gr=torch.autograd.grad(loss_rnc,group_features,retain_graph=True,allow_unused=True)
                norm=lambda grads:float(torch.stack([g.detach().square().sum() for g in grads if g is not None]).sum().sqrt().cpu())
                nc,nr=norm(gc),norm(gr)
                step_rows.append(dict(epoch=epoch,optimizer_step=len(step_rows)+1,patients=len(cat_times),
                    events=int(cat_events.sum()),cox=float(loss_fused.detach()),rnc=float(loss_rnc.detach()),
                    beta=beta,cox_feature_gradient_norm=nc,rnc_feature_gradient_norm=nr,
                    weighted_rnc_feature_gradient_norm=beta*nr,**{k:v for k,v in rnc_fn.last_counts.items() if k not in ('patients','events')}))
                losses_rnc.append(float(loss_rnc.detach()))
                group_features=[]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss at fold {fold}, epoch {epoch}')
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                losses.append(float(loss.detach().cpu()))
                losses_fused.append(float(loss_fused.detach().cpu()))
                losses_ct.append(float(loss_ct.detach().cpu()))
                losses_pa.append(float(loss_pa.detach().cpu()))
                risks_fused, risks_ct, risks_pa = [], [], []
                times, events = [], []

        avg_loss = float(np.mean(losses)) if losses else np.nan
        train_cindex, *_ = concordance_index_censored(
            np.asarray(train_events_np, dtype=int).astype(bool),
            np.asarray(train_times_np, dtype=np.float32),
            np.asarray(train_risks_fused_np, dtype=np.float32),
        )
        train_cindex = float(train_cindex)

        model.eval()
        val_risks_np, val_times_np, val_events_np = [], [], []
        val_alignment_sum, val_count = 0., 0
        val_features=[]
        with torch.no_grad():
            for batch in val_loader:
                ct, pa, event, time, _ = batch
                output = model(ct.to(device), pa.to(device))
                risk = output[0]
                val_features.append(output[3].detach())
                if alignment_weight:
                    val_alignment_sum += float(output[-1].cpu()) * len(time)
                    val_count += len(time)
                val_risks_np.extend(risk.detach().cpu().numpy().reshape(-1).tolist())
                val_times_np.extend(time.detach().cpu().numpy().reshape(-1).tolist())
                val_events_np.extend(event.detach().cpu().numpy().reshape(-1).astype(int).tolist())

        val_risks_arr = np.asarray(val_risks_np, dtype=np.float32)
        val_times_arr = np.asarray(val_times_np, dtype=np.float32)
        val_events_arr = np.asarray(val_events_np, dtype=int)
        val_cindex, *_ = concordance_index_censored(val_events_arr.astype(bool), val_times_arr, val_risks_arr)
        val_cindex = float(val_cindex)
        val_loss = float(criterion(
            torch.as_tensor(val_risks_arr, device=device),
            torch.as_tensor(val_times_arr, device=device),
            torch.as_tensor(val_events_arr, device=device),
        ).cpu())
        val_rnc,val_skipped=partition_rnc(rnc_fn,torch.cat(val_features),val_times_arr,val_events_arr,device)
        # Extra fixed-model Train evaluation must not advance the training RNG.
        with torch.random.fork_rng(devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []):
            train_z=[];eval_risk=[];eval_t=[];eval_e=[]
            with torch.no_grad():
                for ct,pa,event,time,_ in train_eval_loader:
                    out=model(ct.to(device),pa.to(device));train_z.append(out[3].detach())
                    eval_risk.extend(out[0].cpu().tolist());eval_t.extend(time.tolist());eval_e.extend(event.tolist())
            eval_rnc,train_skipped=partition_rnc(rnc_fn,torch.cat(train_z),eval_t,eval_e,device)
            eval_ci=concordance_index_censored(np.asarray(eval_e,bool),np.asarray(eval_t),np.asarray(eval_risk))[0]
        epoch_rows.append(dict(epoch=epoch,train_online_cindex=train_cindex,train_eval_cindex=float(eval_ci),
             val_cindex=val_cindex,train_rnc_eval=eval_rnc,val_rnc_eval=val_rnc,
             train_rnc_skipped_batches=train_skipped,val_rnc_skipped_batches=val_skipped,
             train_rnc_online=float(np.mean(losses_rnc)),train_cox_online=float(np.mean(losses_fused)),val_cox=val_loss))
        pd.DataFrame(epoch_rows).to_csv(checkpoint_dir/'epoch_representation_metrics.csv',index=False)
        pd.DataFrame(step_rows).to_csv(checkpoint_dir/'gradient_steps.csv',index=False)
        components = (f"Fused {loss_label}: {np.mean(losses_fused):.4f}, "
                      f"CT {loss_label}: {np.mean(losses_ct):.4f}, PA {loss_label}: {np.mean(losses_pa):.4f}")
        alignment_log = f' | Train eval RNC: {eval_rnc:.4f} | Val RNC: {val_rnc:.4f}'
        if alignment_weight:
            components += f', PAMT Align: {np.mean(losses_alignment):.4f}'
            val_alignment = val_alignment_sum / val_count
            alignment_log += (f' | Val Align: {val_alignment:.4f} | '
                             f'Val Total Loss: {val_loss + alignment_weight * val_alignment:.4f}')
        print(
            f"Epoch {epoch}/{args.num_epochs} | Train Loss: {avg_loss:.4f} ({components}) | "
            f"Train C-index: {train_cindex:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val C-index: {val_cindex:.4f}{alignment_log}"
        )

        if val_cindex > best_cindex:
            best_cindex = val_cindex
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(model.state_dict(), checkpoint_dir / "best_model.pth")
            wait = 0
        else:
            wait += 1
        if args.patience > 0 and wait >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    print(f"Fold {fold} best C-index: {best_cindex:.4f}")
    return model

