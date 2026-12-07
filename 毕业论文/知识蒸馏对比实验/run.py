import argparse
import joblib,torch
from sksurv.metrics import concordance_index_censored
from protocol import *
from network import Student
from objectives import kd_loss,fit_baseline
from dataset import RadiomicsDataset,build_dataloader
from loss import cox_loss
from cox_utils import evaluate_survival
from utils import seed_everything


def refresh_baseline(model,loader):
    was=model.training
    # All arms execute this same hook; eval iteration must not alter training RNG.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
        model.eval();risks=[];times=[];events=[]
        for ct,e,t,_ in loader:
            risks.extend(model(ct.cuda()).cpu().numpy());times.extend(t.numpy());events.extend(e.numpy())
        baseline=fit_baseline(risks,times,events)
    model.train(was)
    return baseline


def train(model,train_loader,train_eval,val_loader,teacher,cfg,lookup,out,ck):
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    best=-np.inf;wait=0;state=None;curves=[]
    for epoch in range(1,31):
        baseline=refresh_baseline(model,train_eval);model.train();parts=[]
        for ct,e,t,case_ids in train_loader:
            indices=[lookup[k] for k in case_ids];risk,feat=model.forward_features(ct.cuda());e=e.cuda();t=t.cuda()
            cox=cox_loss(risk,t,e)
            kd=kd_loss(cfg['method'],risk,feat,model,teacher['risk'][indices],teacher['features'][indices],
                       teacher['logp'][indices],t,e,baseline)
            loss=cox+cfg['kd_weight']*kd
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite distillation loss')
            opt.zero_grad();loss.backward();opt.step();parts.append([float(cox.detach()),float(kd.detach()),float(loss.detach())])
        model.eval();risks=[];times=[];events=[]
        with torch.no_grad():
            for ct,e,t,_ in val_loader:
                risks.extend(model(ct.cuda()).cpu().numpy());times.extend(t.numpy());events.extend(e.numpy())
        cindex=float(concordance_index_censored(np.asarray(events,bool),np.asarray(times),np.asarray(risks))[0])
        val_cox=float(cox_loss(torch.tensor(risks,device='cuda'),torch.tensor(times,device='cuda'),torch.tensor(events,device='cuda')))
        avg=np.mean(parts,axis=0);row=dict(epoch=epoch,train_batch_cox=float(avg[0]),train_batch_kd=float(avg[1]),
            train_batch_total=float(avg[2]),val_cindex=cindex,val_cox=val_cox,kd_weight=cfg['kd_weight'])
        curves.append(row);pd.DataFrame(curves).to_csv(out/'epochs.csv',index=False);print(row,flush=True)
        if cindex>best:
            best=cindex;selected=epoch;wait=0;state={k:v.detach().clone() for k,v in model.state_dict().items()}
            torch.save(model.state_dict(),ck/'best_model.pth')
        else:wait+=1
        if wait>=10:break
    model.load_state_dict(state)
    return model,selected


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--method',choices=METHODS,required=True);a=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU fallback forbidden')
    torch.set_num_threads(1);method=a.method;c,x=inputs();lookup={k:i for i,k in enumerate(c.case_id)}
    print('METHOD',method,'GPU',torch.cuda.get_device_name(),flush=True)
    for fold in range(5):
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));cfg=config(method)
        target=np.load(HERE/'private/teacher'/f'fold_{fold}.npz')
        assert np.array_equal(target['case_ids'],c.case_id.to_numpy(dtype=str))
        assert np.isnan(target['risk'][va]).all() and np.isfinite(target['risk'][tr]).all()
        teacher={k:torch.tensor(target[k],dtype=torch.float64 if k=='logp' else torch.float32,device='cuda') for k in ['risk','features','logp']}
        out=HERE/'results'/method/f'fold_{fold}';ck=HERE/'checkpoints'/method/f'fold_{fold}'
        out.mkdir(parents=True);ck.mkdir(parents=True)
        seed_everything(123);data=RadiomicsDataset(c,x,tr)
        train_loader=build_dataloader(data,tr,batch_size=32,shuffle=True,num_workers=0,merge_tail=True,pin_memory=True)
        train_eval=build_dataloader(data,tr,batch_size=32,num_workers=0);val=build_dataloader(data,va,batch_size=32,num_workers=0)
        model=Student(method).cuda();dump(ck/'config.json',cfg);joblib.dump(data.preprocessor,ck/'preprocessor.joblib')
        model,selected=train(model,train_loader,train_eval,val,teacher,cfg,lookup,out,ck)
        metrics=evaluate_survival(model,train_eval,val,torch.device('cuda'),save_dir=out)
        dump(out/'metrics.json',dict(method=method,fold=fold,selected_epoch=selected,kd_weight=cfg['kd_weight'],
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),**metrics))
        dump(out/'completed.json',dict(complete=True,method=method,fold=fold,device='cuda'))
        print('COMPLETE',method,fold,metrics['val_cindex'],flush=True)
        del model,teacher;torch.cuda.empty_cache()
    dump(HERE/'completed'/f'{method}.json',dict(complete=True,folds=5,device='cuda'))


if __name__=='__main__':main()
