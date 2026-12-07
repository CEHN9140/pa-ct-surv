import torch
from torch import nn
from model.radiomics import DeepSurv


class Student(DeepSurv):
    def __init__(self,method):
        super().__init__(413,.25)
        # Preserve the exact backbone initialization and post-init RNG for all arms.
        with torch.random.fork_rng(devices=[]):self.adapter=nn.Linear(64,128)
        self.adapter.requires_grad_(method=='fitnet')

    def forward_features(self,x):
        z=self.risk_head[:-1](x)
        return self.risk_head[-1](z).squeeze(-1),z

    def forward(self,x):return self.forward_features(x)[0]
