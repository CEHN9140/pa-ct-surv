"""Stop the attention-weight gradient without replacing the forward SDPA kernel."""
import importlib.util
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
SOURCE=Path(__file__).resolve().parents[1]/'65_token_concat_max_pamt/models.py'
spec=importlib.util.spec_from_file_location('pamt65',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
TokenConcatMaxPAMT=module.TokenConcatMaxPAMT


class DetachedAttention(nn.MultiheadAttention):
    def forward(self,query,key,value,need_weights=False,**kwargs):
        if need_weights or key is not value or query.ndim!=3 or not self.batch_first:
            raise ValueError('Supports the project batch-first cross-reader, shared K/V, no returned weights')
        batch,length,embed=query.shape;source=key.size(1);heads=self.num_heads;dim=embed//heads
        # Mirror installed torch2.6 MHA packed projections/layouts exactly.
        qt=query.transpose(0,1);kt=key.transpose(0,1)
        q,k,v=F._in_projection_packed(qt,kt,kt,self.in_proj_weight,self.in_proj_bias)
        q=q.view(length,batch*heads,dim).transpose(0,1).view(batch,heads,length,dim)
        k=k.view(source,batch*heads,dim).transpose(0,1).view(batch,heads,source,dim)
        v=v.view(source,batch*heads,dim).transpose(0,1).view(batch,heads,source,dim)
        if self.detach_attention:q,k=q.detach(),k.detach()
        out=F.scaled_dot_product_attention(q,k,v,dropout_p=self.dropout if self.training else 0.)
        out=out.permute(2,0,1,3).contiguous().view(batch*length,embed)
        out=F.linear(out,self.out_proj.weight,self.out_proj.bias).view(length,batch,embed)
        return out.transpose(0,1),None


class DetachedTeacher(TokenConcatMaxPAMT):
    def __init__(self,input_dim,feature_groups,alignment_topk=4,detach_attention=True,dropout=.25):
        super().__init__(input_dim,feature_groups,alignment_topk,dropout)
        with torch.random.fork_rng(devices=[]):
            reader=DetachedAttention(256,1,dropout=dropout,batch_first=True)
        reader.load_state_dict(self.coattn.state_dict())
        reader.detach_attention=detach_attention
        self.coattn=reader


def uniform_reference_class():
    path=SOURCE.parents[1]/'68_uniform_reader_pamt_factorial/models.py'
    spec=importlib.util.spec_from_file_location('uniform68',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.UniformReaderTeacher
