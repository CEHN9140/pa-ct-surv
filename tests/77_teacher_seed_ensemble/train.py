"""One seed/fold worker: inner STOP selection, then fresh fixed-epoch outer refit."""
import argparse,contextlib,time
from protocol import *
import joblib,torch,yaml
from dataset import RadiomicsPaDataset,build_dataloader
from models import Teacher
from trainer import select_epochs,refit_fixed_epochs,state_digest
from utils import seed_everything
from cox_utils import evaluate_survival

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,choices=SEEDS,required=True);ap.add_argument('--fold',type=int,choices=range(5),required=True);a=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('GPU required; no CPU fallback')
    torch.set_num_threads(1);device=torch.device('cuda');c,x,groups=inputs();cfg=config()
    fit,stop,train,outer=partition(c,a.fold);roles=roles_info(c,a.fold)
    base=HERE/'checkpoints'/f'seed_{a.seed}'/f'fold_{a.fold}';results=HERE/'results'/f'seed_{a.seed}'/f'fold_{a.fold}'
    private=HERE/'private'/f'seed_{a.seed}'/f'fold_{a.fold}';private.mkdir(parents=True,exist_ok=False)
    np.savez(private/'patient_roles.npz',fit=fit,stop=stop,outer_train=train,outer_val=outer)
    mc=dict(input_dim=413,feature_groups=groups,alignment_topk=4,dropout=.25)
    initial=None;selection=None;start=time.monotonic()
    for phase,training,held in [('inner',fit,stop),('outer',train,outer)]:
        ck=base/phase;res=results/phase;ck.mkdir(parents=True,exist_ok=False);res.mkdir(parents=True,exist_ok=False)
        data=RadiomicsPaDataset(c,x,training)
        train_loader=build_dataloader(data,training,batch_size=1,shuffle=True,num_workers=0,pin_memory=True)
        train_eval=build_dataloader(data,training,batch_size=32,num_workers=0)
        # Outer held-out loader is only iterated AFTER fixed-epoch training completes.
        held_loader=build_dataloader(data,held,batch_size=32,num_workers=0)
        seed_everything(a.seed);model=Teacher(**mc).to(device);digest=state_digest(model)
        if phase=='inner':initial=digest
        else:assert digest==initial,'Outer refit must restart from same fresh initialization, not inner weights'
        opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        (ck/'model_config.yaml').write_text(yaml.safe_dump(mc,sort_keys=False));joblib.dump(data.preprocessor,ck/'preprocessor.joblib')
        dump(ck/'feature_names.json',list(x.columns))
        dump(res/'started.json',dict(seed=a.seed,fold=a.fold,phase=phase,device='cuda',gpu=torch.cuda.get_device_name(),
             initial_parameter_digest=digest,patient_roles=roles,train_patients=len(training),held_patients=len(held),
             initialization='fresh; no project checkpoints loaded'))
        print('START',a.seed,a.fold,phase,torch.cuda.get_device_name(),flush=True)
        phase_start=time.monotonic()
        with (res/'training.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
            if phase=='inner':selection=select_epochs(model,train_loader,held_loader,opt,device,ck,cfg['num_epochs'],cfg['patience'])
            else:refit_fixed_epochs(model,train_loader,opt,device,ck,selection['selected_epoch'])
        saved=torch.load(ck/'best_model.pth',map_location=device,weights_only=True)
        assert all(torch.equal(v,saved[k]) for k,v in model.state_dict().items())
        metrics=evaluate_survival(model,train_eval,held_loader,device,save_dir=res)
        keep=('train_loss','train_cindex','val_loss','val_cindex','auc_36m','auc_60m')
        assert all(np.isfinite(metrics[k]) for k in keep)
        dump(res/'metrics.json',dict(seed=a.seed,fold=a.fold,phase=phase,selected_epoch=selection['selected_epoch'],**{k:metrics[k] for k in keep}))
        dump(res/'completed.json',dict(complete=True,phase=phase,seed=a.seed,fold=a.fold,device='cuda',
            checkpoint_matches_selected_model=True,selected_epoch=selection['selected_epoch'],
            selection_labels='STOP' if phase=='inner' else 'none during training',seconds=time.monotonic()-phase_start))
        print('COMPLETE',a.seed,a.fold,phase,'C',metrics['val_cindex'],flush=True)
        del model,opt,saved,data,train_loader,train_eval,held_loader;torch.cuda.empty_cache()
    dump(results/'completed.json',dict(complete=True,seed=a.seed,fold=a.fold,device='cuda',fits=2,
        selected_epoch=selection['selected_epoch'],fresh_outer_reinitialization_verified=True,
        outer_val_not_used_for_selection=True,roles=roles,seconds=time.monotonic()-start))
if __name__=='__main__':main()
