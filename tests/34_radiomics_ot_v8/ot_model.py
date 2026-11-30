"""Matched cosine-softmax and balanced entropic-OT feature readers."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model.radiomics import RadiomicsTeacher


def transport(similarity,epsilon=.1,tolerance=1e-4,max_iterations=200):
    """Uniform probability marginals; log-domain differentiable Sinkhorn."""
    n,m=similarity.shape[-2:]
    log_kernel=similarity/epsilon  # -(1-cos)/eps differs by a removable constant.
    u=torch.zeros_like(similarity[...,0]);v=torch.zeros_like(similarity[...,0,:])
    for step in range(max_iterations):
        u=-math.log(n)-torch.logsumexp(log_kernel+v.unsqueeze(-2),dim=-1)
        v=-math.log(m)-torch.logsumexp(log_kernel+u.unsqueeze(-1),dim=-2)
        if (step+1)%50==0:
            plan=(log_kernel+u.unsqueeze(-1)+v.unsqueeze(-2)).exp()
            error=torch.maximum((plan.sum(-1)-1/n).abs().amax(),(plan.sum(-2)-1/m).abs().amax())
            if float(error.detach())<=tolerance:return plan
    raise RuntimeError(f'Sinkhorn marginal error {float(error.detach()):g} exceeds {tolerance}')


class CosineReader(nn.MultiheadAttention):
    def __init__(self,mode,epsilon,dropout):
        super().__init__(256,1,dropout=dropout,batch_first=True)
        self.mode,self.epsilon=mode,epsilon

    def forward(self,query,key,value,need_weights=True,**kwargs):
        wq,wk,wv=self.in_proj_weight.chunk(3)
        bq,bk,bv=self.in_proj_bias.chunk(3)
        q=F.linear(query,wq,bq);k=F.linear(key,wk,bk);v=F.linear(value,wv,bv)
        similarity=F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(-2,-1)
        weights=(query.size(1)*transport(similarity,self.epsilon) if self.mode=='ot'
                 else (similarity/self.epsilon).softmax(-1))
        guided=F.dropout(weights,p=self.dropout,training=self.training)@v
        return self.out_proj(guided),weights if need_weights else None


class OTTeacher(RadiomicsTeacher):
    def __init__(self,*args,reader_mode='ot',epsilon=.1,**kwargs):
        super().__init__(*args,**kwargs)
        if reader_mode not in {'ot','softmax'} or epsilon<=0:raise ValueError('Invalid reader')
        if self.alignment_topk is not None:raise ValueError('No auxiliary alignment in this experiment')
        # Preserve identical initial parameters and subsequent RNG across reader choices.
        with torch.random.fork_rng(devices=[]):reader=CosineReader(reader_mode,epsilon,self.coattn.dropout)
        reader.load_state_dict(self.coattn.state_dict())
        self.coattn=reader
