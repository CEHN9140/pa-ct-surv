"""Isolated v8 five-fold grouped UNI/Radiomics teacher, Cox only."""
import argparse
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from grouped_model import GroupTeacher
from data import GroupDataset,loader,full_eval_loader


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--full_eval",action="store_true")
    options=parser.parse_args()
    import torch
    import ct_radiomics_train as training
    from dataset import load_radiomics_cohort,load_radiomics_features
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this experiment')
    device=torch.device('cuda:0')
    tag='uni_cluster8_each25_radiomics_groupfusion_v8_seed123_cuda'
    if options.full_eval:tag+='_fulleval'
    results=HERE/'results'/tag;checkpoints=HERE/'checkpoints'/tag
    training.check_output_dirs(results,checkpoints)
    log=HERE/'logs'/f'{tag}.log';log.parent.mkdir(exist_ok=True)
    print(f'Log: {log}',flush=True)
    with log.open('x',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        torch.set_num_threads(1)
        csv=ROOT/'data/pact_v8/trident_uni/all_label_roi64.csv'
        feature=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
        cohort=load_radiomics_cohort(csv);features=load_radiomics_features(feature,cohort)
        args=SimpleNamespace(num_epochs=30,patience=10,lr=1e-4,weight_decay=5e-4,batch_size=32,
            cox_batch_size=32,dropout=.25,seed=123,survival_loss='cox',lambda_ct=0.,lambda_pa=0.,
            fusion_type='crossattention',radiomics_grouping='class',pa_l2_normalize=False,pa_model='abmil',alignment_weight=0.)
        config=dict(vars(args),model='GroupTeacher',groups=8,patches_per_group=25,
            sharing='All morphology branches share parameters; no cluster identity embedding',
            sampling=('training each cluster <=25 per epoch; evaluation all patches per cluster' if options.full_eval else 'training per epoch; evaluation fixed seed epoch=0; padded patches masked'),
            initialization='New trainable modules, no project unimodal checkpoints',
            protocol='v8 saved 5 folds, outer validation selects epoch, exploratory',
            cohort_csv=str(csv),feature_file=str(feature),device=str(device),
            cohort_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
            source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
        print(json.dumps(config,indent=2),flush=True)
        with patch.object(training,'RadiomicsTeacher',GroupTeacher),patch.object(training,'RadiomicsPaDataset',GroupDataset),patch.object(training,'build_dataloader',full_eval_loader if options.full_eval else loader):
            training.fit_folds(cohort,features,results,checkpoints,args,device,config)
        (results/'completed.json').write_text(json.dumps(dict(folds=5,patients=len(cohort),events=int(cohort.event.sum()),alignment_weight=0)))


if __name__=='__main__':main()
