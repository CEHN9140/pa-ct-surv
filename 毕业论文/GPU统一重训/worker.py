"""Original thesis training entries, all CUDA; normalize outputs for comparison."""
import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
THESIS=HERE.parent
ROOT=THESIS.parent
COMPARE=THESIS/'第三章对比实验'
sys.path[:0]=[str(ROOT),str(COMPARE)]
CORE={'E01':'01_单模态病理','E02':'02_单模态CT','E10':'03_病理CT教师','E11':'04_CT学生_KL'}


def paths(method):
    base=THESIS/CORE[method]
    return base/'结果',base/'模型与配置'


def normalize(method):
    import torch,pandas as pd
    import protocol
    result,checkpoint=paths(method)
    cohort,_,_,_=protocol.inputs()
    for fold in range(5):
        folder=COMPARE/'results'/method/'seed_123'/f'fold_{fold}'
        folder.mkdir(parents=True,exist_ok=False)
        frames={s:protocol.predictions(result/f'fold_{fold}'/f'{s}_predictions.csv',
                   cohort,fold,s,pa_ids=method=='E01') for s in ['train','val']}
        pd.concat(frames.values()).to_csv(folder/'predictions.csv',index=False)
        row=protocol.metrics(frames['train'],frames['val'])
        state=torch.load(checkpoint/f'fold_{fold}'/'best_model.pth',map_location='cpu',weights_only=True)
        row.update(trainable_parameters=sum(v.numel() for v in state.values()),
                   training_seconds=None,best_epoch=None)
        protocol.dump(folder/'metrics.json',row)
        protocol.dump(folder/'complete.json',dict(method=method,fold=fold,device='cuda',
                       newly_trained=True,smoke_only=False,**row))
        protocol.dump(folder/'source.json',dict(results=str(result),checkpoint=str(checkpoint/f'fold_{fold}'),
                       original_training_device='cuda',initialization='new; no project unimodal warmstart'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--method',required=True);a=ap.parse_args()
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1)
    print('GPU:',torch.cuda.get_device_name(0),'method:',a.method,flush=True)
    import protocol
    if a.method in ['E03','E04','E06','E07','E08','E09']:
        import run
        sys.argv=[str(COMPARE/'run.py'),'--method',a.method]
        run.main()
    elif a.method=='E05':
        import reuse
        sys.argv=[str(COMPARE/'reuse.py'),'--method','E05']
        reuse.main()
    elif a.method in CORE:
        result,checkpoint=paths(a.method)
        common=['--num_epochs','30','--patience','10','--lr','1e-4','--weight_decay','5e-4',
                '--dropout','0.25','--seed','123','--results_root',str(result),
                '--checkpoint_root',str(checkpoint)]
        log=THESIS/CORE[a.method]/'训练日志.log'
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w',buffering=1) as out,contextlib.redirect_stdout(out),contextlib.redirect_stderr(out):
            if a.method=='E01':
                import path_train
                assert path_train.DEVICE.type=='cuda'
                sys.argv=['path_train.py',*common,'--data_dir',str(ROOT/'data/pact_v8/eagle_top25'),
                    '--ct_roi_size','64','--feature_dim','1280','--pa_model','abmil',
                    '--survival_loss','cox','--cox_batch_size','32','--num_workers','0']
                path_train.main()
            else:
                import ct_radiomics_train
                sys.argv=['ct_radiomics_train.py',*common,'--device','cuda','--batch_size','32',
                    '--cohort_csv',str(ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv')]
                if a.method=='E10':
                    sys.argv+=['--fusion_type','crossattention','--radiomics_grouping','class',
                        '--pa_model','abmil','--pa_l2_normalize','0','--alignment_weight','10','--alignment_topk','2']
                if a.method=='E11':
                    sys.argv+=['--teacher_results',str(paths('E10')[0]),'--alpha_kd','10',
                               '--distill_mode','listwise_kd','--kd_temperature','8']
                ct_radiomics_train.main(teacher=a.method=='E10')
        import yaml
        cfg=yaml.safe_load((result/'run_config.yaml').read_text())
        cfg['device']='cuda'
        cfg['gpu_name']=torch.cuda.get_device_name(0)
        (result/'run_config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True))
        normalize(a.method)
    else:raise ValueError(a.method)
    (HERE/'completed').mkdir(exist_ok=True)
    protocol.dump(HERE/'completed'/f'{a.method}.json',dict(method=a.method,folds=5,
        state='completed',device='cuda',finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')))


if __name__=='__main__':main()
