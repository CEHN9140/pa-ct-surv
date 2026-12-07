import importlib.util
import torch
from torch.nn import functional as F
from protocol import ROOT
from loss import risk_set_listwise_kd,mse_distill_loss

_spec=importlib.util.spec_from_file_location('patient_probability50',ROOT/'tests/50_cox_probability_kd/probability.py')
_probability=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_probability)
fit_baseline=_probability.fit_baseline
log_bins=_probability.log_bins
probability_kl=_probability.probability_kl


def relational_kd(student,teacher):
    teacher=teacher.detach()
    if len(student)<2:return student.sum()*0.
    def distance(z):
        d=torch.cdist(z,z,p=2)
        mask=~torch.eye(len(z),dtype=torch.bool,device=z.device)
        scale=d[mask].mean().clamp_min(1e-12)
        return d/scale
    distance_loss=F.smooth_l1_loss(distance(student),distance(teacher))
    def angles(z):
        differences=F.normalize(z.unsqueeze(0)-z.unsqueeze(1),p=2,dim=-1,eps=1e-12)
        return torch.bmm(differences,differences.transpose(1,2))
    angle_loss=F.smooth_l1_loss(angles(student),angles(teacher))
    return distance_loss+2.*angle_loss


def kd_loss(method,risk,features,model,targets,teacher_features,teacher_logp,time,event,baseline):
    if method=='no_kd':return risk.sum()*0.
    if method=='mse':return mse_distill_loss(risk,targets)
    if method=='fitnet':return F.mse_loss(model.adapter(features),teacher_features.detach())
    if method=='rkd':return relational_kd(features,teacher_features)
    if method=='probability_kl':return probability_kl(log_bins(risk,baseline),teacher_logp)
    if method=='listwise_kl':return risk_set_listwise_kd(risk,targets,time,event,temperature=8.)
    raise ValueError(method)
