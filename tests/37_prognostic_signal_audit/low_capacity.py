"""Same fixed EAGLE patch means, linear versus nonlinear Cox heads."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from common import HERE,COHORT,FEATURE
from dataset import load_radiomics_cohort,load_path_feature
import ct_radiomics_train as training


class LinearCox(nn.Module):
    def __init__(self,input_dim,dropout=.25):
        super().__init__();self.linear=nn.Linear(input_dim,1)
        nn.init.xavier_uniform_(self.linear.weight);nn.init.zeros_(self.linear.bias)
    def forward(self,x):return self.linear(x).squeeze(-1)


def main():
    p=argparse.ArgumentParser();p.add_argument('--head',choices=['linear','mlp'],required=True);head=p.parse_args().head
    result=HERE/'results'/f'meanpool_{head}';ck=HERE/'checkpoints'/f'meanpool_{head}';log=HERE/'logs'/f'meanpool_{head}.log';log.parent.mkdir(exist_ok=True)
    training.check_output_dirs(result,ck)
    with log.open('x',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        torch.set_num_threads(1)
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        cohort=load_radiomics_cohort(COHORT)
        features=pd.DataFrame(torch.stack([load_path_feature(p,1280).mean(0) for p in cohort.pa_path]).numpy())
        # fit_folds normally Z-scores vector features; disable scaling for this raw-feature comparison.
        from dataset import RadiomicsDataset
        class RawMeanDataset(RadiomicsDataset):
            def __init__(self,*a,**kw):
                super().__init__(*a,**kw)
                self.features=torch.tensor(features.to_numpy(),dtype=torch.float32)
                from sklearn.preprocessing import FunctionTransformer
                self.preprocessor=FunctionTransformer()
        args=SimpleNamespace(num_epochs=30,patience=10,lr=1e-4,weight_decay=5e-4,batch_size=32,dropout=.25,seed=123)
        config=dict(vars(args),model=f'MeanPool_{head}',raw_features=True,input_dim=1280,protocol='v8 five folds, validation selects epoch',initialization='new risk head, frozen public patch features')
        with patch.object(training,'RadiomicsDataset',RawMeanDataset):
            if head=='linear':
                with patch.object(training,'DeepSurv',LinearCox):training.fit_folds(cohort,features,result,ck,args,torch.device('cuda:0'),config)
            else:training.fit_folds(cohort,features,result,ck,args,torch.device('cuda:0'),config)
        (result/'completed.json').write_text(json.dumps(dict(folds=5,patients=len(cohort),head=head)))


if __name__=='__main__':main()
