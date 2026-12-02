"""Collection-stratified partial likelihood, normalized by total batch events."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from loss import cox_loss

def stratified_cox(risk,time,event,strata):
 total=event.sum()
 if total<=0:return risk.sum()*0.
 result=risk.sum()*0.
 for group in torch.unique(strata):
  keep=strata==group;n=event[keep].sum()
  if n>0:result=result+n*cox_loss(risk[keep],time[keep],event[keep])
 return result/total
