import argparse,contextlib,time
from types import SimpleNamespace
import joblib,torch
from protocol import *
from network import InteractionTeacher
from dataset import RadiomicsPaDataset,build_dataloader
from pact_train import train_pact
from cox_utils import evaluate_survival
from utils import seed_everything


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,choices=range(5),required=True);a=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('GPU required; CPU fallback forbidden')
    torch.set_num_threads(1);fold=a.fold;c,x,_=inputs()
    tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold))
    data=RadiomicsPaDataset(c,x,tr)
    for variant in ['additive','interaction']:
        out=HERE/'results'/variant/f'fold_{fold}';ck=HERE/'checkpoints'/variant/f'fold_{fold}'
        out.mkdir(parents=True);ck.mkdir(parents=True)
        cfg=config(variant);seed_everything(123)
        train=build_dataloader(data,tr,batch_size=1,shuffle=True,num_workers=0)
        train_eval=build_dataloader(data,tr,batch_size=32,num_workers=0)
        val=build_dataloader(data,va,batch_size=32,num_workers=0)
        model_cfg=dict(input_dim=x.shape[1],variant=variant,dropout=.25,rank=4)
        (ck/'model_config.yaml').write_text(yaml.safe_dump(model_cfg))
        dump(ck/'training_config.json',cfg);joblib.dump(data.preprocessor,ck/'preprocessor.joblib')
        m=InteractionTeacher(**model_cfg).cuda()
        optimizer=torch.optim.Adam(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        print('START',variant,fold,torch.cuda.get_device_name(),flush=True);start=time.monotonic()
        with (out/'training.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
            m=train_pact(m,train,val,optimizer,SimpleNamespace(**cfg),torch.device('cuda'),fold,ck)
        metrics=evaluate_survival(m,train_eval,val,torch.device('cuda'),save_dir=out)
        # Decompose fixed-checkpoint scores, including zeroing only the learned interaction.
        m.eval()
        for split,indices in [('train',tr),('val',va)]:
            components=[]
            with torch.no_grad():
                for start_i in range(0,len(indices),32):
                    ids=indices[start_i:start_i+32]
                    ct=data.features[ids].cuda();pa=torch.stack([data.path_features[i] for i in ids]).cuda()
                    components.append(torch.stack(m.components(ct,pa),dim=1).cpu().numpy())
            private=HERE/'private/components'/variant;private.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(private/f'fold_{fold}_{split}.npz',components=np.concatenate(components),
                                case_ids=c.iloc[indices].case_id.to_numpy(dtype=str))
        dump(out/'metrics.json',dict(variant=variant,fold=fold,**metrics))
        dump(out/'completed.json',dict(device='cuda',seconds=time.monotonic()-start,variant=variant,fold=fold))
        print('COMPLETE',variant,fold,metrics['val_cindex'],flush=True)
        del m,optimizer;torch.cuda.empty_cache()
    from interventions import run_fold
    run_fold(fold,data,c)
    dump(HERE/'completed'/f'fold_{fold}.json',dict(complete=True,device='cuda'))


if __name__=='__main__':main()
