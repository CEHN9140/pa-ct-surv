"""Record actual loss gradients before Adam adds its weight-decay term."""
import torch
import pandas as pd
class LoggingAdam(torch.optim.Adam):
    def __init__(self,model,**kwargs):
        super().__init__(model.parameters(),**kwargs)
        self.tracked={name:p for name,p in model.named_parameters() if name in
          ('up.weight','uc.weight','wo.weight','token_fusion.0.weight','pa_projection.0.weight') or name.startswith('ct_encoders.') and name.endswith('.0.weight')}
        self.rows=[]
    def step(self,closure=None):
        if closure is not None:raise ValueError('This trainer does not use closure steps')
        row={'optimizer_step':len(self.rows)+1}
        for name,p in self.tracked.items():
            row[name+'_grad_norm']=float(p.grad.detach().norm()) if p.grad is not None else 0.
            row[name+'_grad_present']=p.grad is not None
            row[name+'_weight_norm']=float(p.detach().norm())
        self.rows.append(row)
        return super().step()
    def save(self,path):pd.DataFrame(self.rows).to_csv(path,index=False)
