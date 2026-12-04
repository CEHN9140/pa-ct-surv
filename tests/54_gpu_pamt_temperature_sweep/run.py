"""Thin CLI adapter: original GPU trainer, one parameter changed per axis."""
import argparse,json,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
TEACHER=ROOT/'毕业论文/03_病理CT教师/结果'
STUDENT=ROOT/'毕业论文/04_CT学生_KL/结果'
WEIGHTS=[0.,.1,1.,5.,20.]
TEMPERATURES=[.5,1.,2.,4.,16.]


def tag(kind,value):return f'{kind}_{value:g}'


def command(kind,value):
    if value not in (WEIGHTS if kind=='pamt' else TEMPERATURES):raise ValueError((kind,value))
    name=tag(kind,value)
    args=['ct_radiomics_train.py','--device','cuda','--cohort_csv',str(ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'),
        '--num_epochs','30','--patience','10','--lr','1e-4','--weight_decay','5e-4',
        '--dropout','.25','--seed','123','--batch_size','32',
        '--results_root',str(HERE/'results'/name),'--checkpoint_root',str(HERE/'checkpoints'/name)]
    if kind=='pamt':
        args+=['--fusion_type','crossattention','--radiomics_grouping','class','--pa_model','abmil',
               '--pa_l2_normalize','0','--alignment_weight',str(value),'--alignment_topk','2']
    else:
        args+=['--teacher_results',str(TEACHER),'--alpha_kd','10','--distill_mode','listwise_kd',
               '--kd_temperature',str(value)]
    return args


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['pamt','temperature'],required=True)
    ap.add_argument('--value',type=float,required=True);a=ap.parse_args()
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    import ct_radiomics_train
    sys.argv=command(a.kind,a.value)
    print('GPU:',torch.cuda.get_device_name(0),'CLI:',sys.argv,flush=True)
    ct_radiomics_train.main(teacher=a.kind=='pamt')
    (HERE/'results'/tag(a.kind,a.value)/'completed.json').write_text(json.dumps(dict(
        kind=a.kind,value=a.value,folds=5,device='cuda',completed_at=time.strftime('%Y-%m-%d %H:%M:%S%z'))))


if __name__=='__main__':main()
