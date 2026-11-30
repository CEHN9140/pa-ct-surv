"""v8 EAGLE/7-class Radiomics teacher; matched cosine readers, Cox only."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from ot_model import OTTeacher


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['ot','softmax'],required=True)
    opts=parser.parse_args()
    import torch
    import ct_radiomics_train as training
    from dataset import load_radiomics_cohort,load_radiomics_features
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    tag=f'eagle_top25_radiomics_cosine_{opts.mode}_eps0.1_cox_v8_seed123'
    results=HERE/'results'/tag;checkpoints=HERE/'checkpoints'/tag
    training.check_output_dirs(results,checkpoints)
    log=HERE/'logs'/f'{tag}.log';log.parent.mkdir(exist_ok=True)
    print(f'Log: {log}',flush=True)
    with log.open('x',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        torch.set_num_threads(1)
        csv=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'
        feature=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
        cohort=load_radiomics_cohort(csv);features=load_radiomics_features(feature,cohort)
        args=SimpleNamespace(num_epochs=30,patience=10,lr=1e-4,weight_decay=5e-4,batch_size=32,
            cox_batch_size=32,dropout=.25,seed=123,survival_loss='cox',lambda_ct=0.,lambda_pa=0.,
            fusion_type='crossattention',radiomics_grouping='class',pa_l2_normalize=False,pa_model='abmil',alignment_weight=0.)
        config=dict(vars(args),model='OTTeacher',reader_mode=opts.mode,epsilon=.1,
            similarity='cosine of MHA internal projected Q/K; softmax uses cosine/0.1',
            transport='uniform a=1/25,b=1/7; output weights=25P; log Sinkhorn 50..200 iterations, absolute marginal tolerance1e-4',
            attention_dropout='0.25 after weights, same as baseline; marginals hold before dropout and in eval',
            initialization='new trainable modules; no project unimodal checkpoint',device='cuda:0',
            protocol='v8 saved5folds; validation C-index selects epoch; exploratory',
            cohort_csv=str(csv),feature_file=str(feature),
            cohort_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
            feature_sha256=hashlib.sha256(feature.read_bytes()).hexdigest(),
            source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
        print(json.dumps(config,indent=2),flush=True)
        with patch.object(training,'RadiomicsTeacher',partial(OTTeacher,reader_mode=opts.mode,epsilon=.1)):
            training.fit_folds(cohort,features,results,checkpoints,args,torch.device('cuda:0'),config)
        (results/'completed.json').write_text(json.dumps(dict(folds=5,patients=len(cohort),reader_mode=opts.mode)))


if __name__=='__main__':main()
