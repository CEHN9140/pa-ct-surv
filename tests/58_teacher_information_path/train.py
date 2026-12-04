"""Five outer-fold workers: fresh A/B fits, then frozen C/D diagnostics."""
import argparse,contextlib,time
from types import SimpleNamespace
import joblib,torch
from protocol import *
from models import MatchedTeacher
from dataset import RadiomicsPaDataset,build_dataloader
from pact_train import train_pact
from cox_utils import evaluate_survival
from utils import seed_everything
from inference import run_fold


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,choices=range(5),required=True);a=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);device=torch.device('cuda');fold=a.fold;c,x,groups=inputs()
    tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold))
    data=RadiomicsPaDataset(c,x,tr)
    for variant in ['A','B']:
        folder=HERE/'results'/variant/f'fold_{fold}';checkpoint=HERE/'checkpoints'/variant/f'fold_{fold}'
        folder.mkdir(parents=True);checkpoint.mkdir(parents=True)
        cfg=config(variant);seed_everything(123)
        train=build_dataloader(data,tr,batch_size=1,shuffle=True,num_workers=0)
        train_eval=build_dataloader(data,tr,batch_size=32,num_workers=0);val=build_dataloader(data,va,batch_size=32,num_workers=0)
        model_config=dict(input_dim=x.shape[1],variant=variant,fusion_type='crossattention',
                          dropout=.25,pa_model='abmil',pa_l2_normalize=False,feature_groups=groups)
        (checkpoint/'model_config.yaml').write_text(yaml.safe_dump(model_config,sort_keys=False))
        joblib.dump(data.preprocessor,checkpoint/'preprocessor.joblib')
        model=MatchedTeacher(**model_config).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
        print('START',variant,'fold',fold,'GPU',torch.cuda.get_device_name(),flush=True);start=time.monotonic()
        with (folder/'training.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
            model=train_pact(model,train,val,optimizer,SimpleNamespace(**cfg),device,fold,checkpoint)
        metrics=evaluate_survival(model,train_eval,val,device,save_dir=folder)
        dump(folder/'metrics.json',dict(fold=fold,variant=variant,**metrics))
        dump(folder/'completed.json',dict(variant=variant,fold=fold,device='cuda',training_seconds=time.monotonic()-start,
            instantiated_parameters=sum(p.numel() for p in model.parameters()),**metrics))
        print('COMPLETE',variant,fold,metrics['val_cindex'],flush=True)
        del model,optimizer;torch.cuda.empty_cache()
    run_fold(fold,data,c,groups,device)
    dump(HERE/'completed'/f'fold_{fold}.json',dict(complete=True,models=['A','B'],diagnostics=['C','D'],device='cuda'))


if __name__=='__main__':main()
