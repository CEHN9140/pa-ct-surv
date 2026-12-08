"""Two risk sets over the same patients, never double patients/events by stacking."""
import torch
from loss.survival_loss import cox_loss

def multiview_loss(full,masked,times,events,align_full,align_masked,weight=1.):
    cox_full=cox_loss(full,times,events);cox_masked=cox_loss(masked,times,events)
    cox=.5*(cox_full+cox_masked)
    align=.5*(align_full+align_masked)
    cons=(full-masked).square().mean()
    return cox+.1*align+weight*cons,dict(cox=cox,cox_full=cox_full,cox_masked=cox_masked,pamt=align,consistency=cons)
