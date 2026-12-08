"""One GPU worker per arm, five independent fold fits in order."""
import argparse,contextlib,time
from types import SimpleNamespace
from protocol import *
import joblib,numpy as np,torch,yaml
from gradient_logging import LoggingAdam
from models import NormalizedLocalTeacher
from dataset import RadiomicsPaDataset,build_dataloader
from pact_train import train_pact
from cox_utils import evaluate_survival
from utils import seed_everything


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=ARMS,required=True)
    ap.add_argument('--fold',type=int,choices=range(5),required=True)
    opts=ap.parse_args();arm=opts.arm;topk,weight=SETTINGS[arm]
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required; CPU fallback forbidden')
    torch.set_num_threads(1);device=torch.device('cuda');c,x,groups=inputs();cfg=config(arm)
    for fold in [opts.fold]:
        seed_everything(cfg['seed'])
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold))
        data=RadiomicsPaDataset(c,x,tr)
        train=build_dataloader(data,tr,batch_size=1,shuffle=True,num_workers=0,pin_memory=True)
        train_eval=build_dataloader(data,tr,batch_size=32,num_workers=0)
        val=build_dataloader(data,va,batch_size=32,num_workers=0)
        result=HERE/'results'/arm/f'fold_{fold}';ckpt=HERE/'checkpoints'/arm/f'fold_{fold}'
        result.mkdir(parents=True,exist_ok=False);ckpt.mkdir(parents=True,exist_ok=False)
        mc=dict(input_dim=413,feature_groups=groups,alignment_topk=topk,mode=MODES[arm],rank=RANK,dropout=.25)
        (ckpt/'model_config.yaml').write_text(yaml.safe_dump(mc,sort_keys=False))
        joblib.dump(data.preprocessor,ckpt/'preprocessor.joblib')
        dump(ckpt/'feature_names.json',list(x.columns))
        model=NormalizedLocalTeacher(**mc).to(device)
        opt=LoggingAdam(model,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        dump(result/'started.json',dict(arm=arm,fold=fold,device='cuda',gpu=torch.cuda.get_device_name(),
             train_patients=len(tr),val_patients=len(va),risk_head=str(model.risk_head),
             parameters=sum(p.numel() for p in model.parameters())))
        print(f'START {arm} fold {fold} | GPU {torch.cuda.get_device_name()} | Normalized local fusion {MODES[arm]} rank16, WOstd0.001 | Cox + {weight:g} * PAMT Top{topk}',flush=True)
        start=time.monotonic()
        with (result/'training.log').open('w',buffering=1) as out,contextlib.redirect_stdout(out):
            model=train_pact(model,train,val,opt,SimpleNamespace(**cfg),device,fold,ckpt)
        opt.save(result/'gradient_steps.csv')
        saved=torch.load(ckpt/'best_model.pth',map_location=device,weights_only=True)
        assert all(torch.equal(v,saved[k]) for k,v in model.state_dict().items())
        metrics=evaluate_survival(model,train_eval,val,device,save_dir=result)
        assert all(np.isfinite(metrics[k]) for k in ('train_cindex','val_cindex','auc_36m','auc_60m'))
        dump(result/'metrics.json',dict(arm=arm,topk=topk,alignment_weight=weight,fold=fold,**metrics))
        dump(result/'completed.json',dict(complete=True,arm=arm,fold=fold,device='cuda',
             checkpoint_matches_selected_model=True,seconds=time.monotonic()-start))
        print(f'COMPLETE {arm} fold {fold} | Val C {metrics["val_cindex"]:.6f}',flush=True)
        del model,opt,saved,data,train,train_eval,val;torch.cuda.empty_cache()


if __name__=='__main__': main()
