"""Small hypothesis-specific models; never load project unimodal weights."""
import sys
from pathlib import Path
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from model.abmil_cox import ABMIL
from model.radiomics import DeepSurv,RadiomicsTeacher

class PrototypeRisk(nn.Module):
 def __init__(self,joint=False):
  super().__init__();self.joint=joint
  self.projection=nn.Sequential(nn.Linear(1024,128),nn.ReLU(),nn.Dropout(.25))
  self.attention=nn.Sequential(nn.Linear(128,32),nn.Tanh(),nn.Dropout(.25),nn.Linear(32,1))
  self.post=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Dropout(.25))
  self.head=nn.Sequential(nn.Linear(80,64),nn.ReLU(),nn.Dropout(.25),nn.Linear(64,1)) if joint else nn.Linear(64,1)
 def forward(self,x,p,mask):
  if not mask.any(1).all():raise ValueError('All-empty prototype bag')
  h=self.projection(x);a=self.attention(h).squeeze(-1).masked_fill(~mask,-torch.inf).softmax(1)
  z=self.post((a[:,:,None]*h).sum(1));z=torch.cat([z,p],1) if self.joint else z
  return self.head(z).squeeze(-1)

def offset_risk(base,delta):return base.detach()+delta

class Correction(nn.Module):
 def __init__(self,arm,input_dim,groups,width=64):
  super().__init__();self.arm=arm
  if arm=='B4':
   self.cross=RadiomicsTeacher(input_dim,'crossattention',dropout=.25,feature_groups=groups)
   self.cross.ct_risk=nn.Identity();self.cross.pa_branch.risk_head=nn.Identity();last=self.cross.fusion.net[-1]
   nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
  else:
   if arm in ['B1','B3']:
    self.path=ABMIL(in_dim=1280,dropout=.25);self.path.risk_head=nn.Identity()
    self.path_head=nn.Sequential(nn.Linear(256,width),nn.ReLU(),nn.Dropout(.25),nn.Linear(width,1))
    nn.init.zeros_(self.path_head[-1].weight);nn.init.zeros_(self.path_head[-1].bias)
   if arm in ['B2','B3']:
    self.ct=DeepSurv(input_dim,.25).risk_head[:-1]
    self.ct_head=nn.Sequential(nn.Linear(64,width),nn.ReLU(),nn.Dropout(.25),nn.Linear(width,1))
    nn.init.zeros_(self.ct_head[-1].weight);nn.init.zeros_(self.ct_head[-1].bias)
 def forward(self,ct,pa):
  if self.arm=='B4':return self.cross(ct,pa)[0]
  out=0
  if hasattr(self,'path'):out=out+self.path_head(self.path(pa)[1]).squeeze(-1)
  if hasattr(self,'ct'):out=out+self.ct_head(self.ct(ct)).squeeze(-1)
  return out

def increment_model(arm,input_dim,groups):
 if arm!='B3':return Correction(arm,input_dim,groups)
 target=sum(p.numel() for p in Correction('B4',input_dim,groups).parameters())
 tiny=Correction('B3',input_dim,groups,width=1);one=sum(p.numel() for p in tiny.parameters())
 width=max(1,round((target-one)/324+1));model=Correction('B3',input_dim,groups,width)
 model.matched_head_width=width
 assert abs(sum(p.numel() for p in model.parameters())/target-1)<.01
 return model
