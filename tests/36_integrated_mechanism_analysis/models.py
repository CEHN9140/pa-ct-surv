"""Isolated controlled models and objective adaptations."""
import importlib.util
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

group=load('integrated_group',ROOT/'tests/33_cluster_conditioned_teacher/grouped_model.py')
readers=load('integrated_readers',ROOT/'tests/34_radiomics_ot_v8/ot_model.py')


class Hierarchical(group.GroupTeacher):
    def __init__(self,*args,pathology_only=False,**kwargs):
        super().__init__(*args,**kwargs);self.pathology_only=pathology_only
        # Same shared pathology architecture; unused CT modules are removed in PA-only arm.
        if pathology_only:
            del self.ct_encoders,self.cross,self.query,self.ct_score,self.fusion
    def forward(self,ct,pa):
        valid=pa[...,1024]>0;active=valid.any(-1)
        if not active.any(-1).all():raise ValueError('No valid pathology group')
        h=self.compression(pa[...,:1024])
        p=self.pa_post(group.pool(h,self.pa_score(h),valid))
        if self.pathology_only:u=p
        else:
            tokens=torch.stack([enc(ct[:,idx]) for enc,idx in zip(self.ct_encoders,self.feature_groups.values())],1)
            # Eight DFS-trained morphology representations, not 200 patch queries.
            c,_=self.cross(p,tokens,tokens,need_weights=False)
            u=self.fusion(torch.cat([p,c],-1))
        patient=group.pool(u,self.group_score(u),active)
        risk=self.risk_head(patient).squeeze(-1)
        return risk,risk,risk


def unbalanced_plan(sim,epsilon=.1,rho=1.,tol=1e-5):
    # KL(P||a*b) entropy convention, true cost1-cos: constants matter here.
    n,m=sim.shape[-2:];la=-math.log(n);lb=-math.log(m)
    kernel=(sim-1)/epsilon+la+lb
    u=torch.zeros_like(sim[...,0]);v=torch.zeros_like(sim[...,0,:]);power=rho/(rho+epsilon)
    for step in range(300):
        old_u=u;old_v=v
        u=power*(la-torch.logsumexp(kernel+v.unsqueeze(-2),-1))
        v=power*(lb-torch.logsumexp(kernel+u.unsqueeze(-1),-2))
        if (step+1)%50==0 and float(torch.maximum((u-old_u).abs().max(),(v-old_v).abs().max()).detach())<tol:
            return (kernel+u.unsqueeze(-1)+v.unsqueeze(-2)).exp()
    raise RuntimeError('Unbalanced Sinkhorn did not converge')


class UnbalancedReader(readers.CosineReader):
    def forward(self,query,key,value,need_weights=True,**kwargs):
        wq,wk,wv=self.in_proj_weight.chunk(3);bq,bk,bv=self.in_proj_bias.chunk(3)
        q=F.linear(query,wq,bq);k=F.linear(key,wk,bk);v=F.linear(value,wv,bv)
        sim=F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(-2,-1)
        plan=unbalanced_plan(sim)
        weights=plan/plan.sum(-1,keepdim=True).clamp_min(1e-12)
        return self.out_proj(F.dropout(weights,self.dropout,self.training)@v),weights if need_weights else None


class UnbalancedTeacher(readers.OTTeacher):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        with torch.random.fork_rng(devices=[]):reader=UnbalancedReader('ot',.1,self.coattn.dropout)
        reader.load_state_dict(self.coattn.state_dict());self.coattn=reader


def centered_mse(student,teacher):
    return F.mse_loss(student-student.mean(),teacher.detach()-teacher.detach().mean())


def matched_loss(loss,reference,risk):
    g=torch.autograd.grad(loss,risk,retain_graph=True)[0].detach().norm()
    target=torch.autograd.grad(reference,risk,retain_graph=True)[0].detach().norm()
    scale=(target/g.clamp_min(1e-12)).clamp(max=100.)
    return loss*scale,scale
