"""Joint pathology-query / MedicalNet layer4-key-value teacher on saved folds."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from dataset import Pa_CT_Dataset, build_dataloader, cv_splits
from model.path_query_ct import PathQueryCTModel
from pact_train import train_pact, build_pact_optimizer
from cox_utils import evaluate_survival
from utils import save_run_config, save_cv_results, seed_everything


def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_dir',default=str(root/'data/pact_v8/eagle_top25'))
    p.add_argument('--pa_model',choices=['abmil','gabmil'],default='abmil')
    p.add_argument('--ct_pretrained_path',default=str(root/'model/ct_pretrain/resnet_18_23dataset.pth'))
    p.add_argument('--num_epochs',type=int,default=30)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--ct_backbone_lr',type=float,default=1e-5)
    p.add_argument('--weight_decay',type=float,default=5e-4)
    p.add_argument('--dropout',type=float,default=.25)
    p.add_argument('--cox_batch_size',type=int,default=32)
    p.add_argument('--num_workers',type=int,default=8)
    p.add_argument('--seed',type=int,default=123)
    p.add_argument('--results_root',required=True)
    p.add_argument('--checkpoint_root',required=True)
    a=p.parse_args()
    for folder in (a.results_root,a.checkpoint_root):
        if Path(folder).exists() and any(Path(folder).iterdir()):raise FileExistsError(folder)
    if not torch.cuda.is_available():raise RuntimeError('MedicalNet spatial teacher requires CUDA')
    a.survival_loss='cox';a.lambda_ct=a.lambda_pa=0.
    a.ct_roi_size=64;a.pa_feature_dim=1280;a.pa_l2_normalize=False
    a.ct_model='resnet18';a.fusion_type='path_query_ct_layer4'
    a.ct_token_source='layer4';a.ct_token_grid=[8,8,8];a.attention_dim=256
    a.attention_heads=1;a.fusion_l2_normalize=False;a.alignment_weight=0.
    a.initialization='Public MedicalNet weights; other modules new; no downstream unimodal checkpoints'
    a.cohort_sha256=hashlib.sha256((Path(a.data_dir)/'all_label_roi64.csv').read_bytes()).hexdigest()
    a.version='pact_v8'
    tag=Path(a.results_root).name
    save_run_config(a,'pact',tag)
    data=Pa_CT_Dataset(a.data_dir,roi_size=64,feature_dim=1280)
    print(f'{len(data)} paired patients | {a.pa_model} Raw Top25 | CT layer4 512 tokens | PA Q / CT KV | fused Cox only',flush=True)
    rows=[];device=torch.device('cuda')
    for fold,(fit,val) in enumerate(cv_splits(data.samples)):
        print(f'\nFold {fold}/4 | Train {len(fit)} | Val {len(val)}',flush=True)
        seed_everything(a.seed)
        train=build_dataloader(data,indices=fit,batch_size=1,shuffle=True,num_workers=a.num_workers)
        valid=build_dataloader(data,indices=val,batch_size=1,shuffle=False,num_workers=a.num_workers)
        model=PathQueryCTModel(ct_pretrained_path=a.ct_pretrained_path,dropout=a.dropout,
                               pa_l2_normalize=False,pa_model=a.pa_model).to(device)
        checkpoint=Path(a.checkpoint_root)/f'fold_{fold}';checkpoint.mkdir(parents=True)
        optimizer=build_pact_optimizer(model,a.lr,a.weight_decay,a.ct_backbone_lr)
        model=train_pact(model,train,valid,optimizer,a,device,fold,checkpoint)
        metrics=evaluate_survival(model,train,valid,device,save_dir=Path(a.results_root)/f'fold_{fold}')
        print(f'Fold {fold}: {metrics}',flush=True)
        rows.append(dict(fold=fold,**metrics))
    save_cv_results(rows,a.results_root)
    Path(a.results_root,'completed.json').write_text(json.dumps(dict(folds=5,patients=len(data))))


if __name__=='__main__':main()
