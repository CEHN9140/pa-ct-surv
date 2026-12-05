"""Same Test58-B fused function; auxiliary heads read the exact fused features."""
import importlib.util
import torch
from protocol import ROOT

_spec=importlib.util.spec_from_file_location('matched61',ROOT/'tests/58_teacher_information_path/models.py')
_m=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_m)


class Teacher(_m.MatchedTeacher):
    def __init__(self,input_dim,feature_groups):
        super().__init__(input_dim,variant='B',fusion_type='crossattention',dropout=.25,
                         pa_model='abmil',pa_l2_normalize=False,feature_groups=feature_groups)

    def forward(self,ct,pa):
        rp,zp,_=self.pa_branch(pa)
        tokens=torch.stack([enc(ct[:,ids]) for enc,ids in zip(self.ct_encoders,self.feature_groups.values())],1)
        zc=_m.value_readout(self.coattn,tokens).mean(1)
        return self.fusion(zc,zp),self.ct_risk(zc).squeeze(-1),rp

    def groups(self):
        pa=[p for name,p in self.pa_branch.named_parameters() if not name.startswith('risk_head.')]
        ct=list(self.ct_encoders.parameters())+list(self.coattn.parameters())
        return dict(pa=pa,ct=ct,pa_head=list(self.pa_branch.risk_head.parameters()),
                    ct_head=list(self.ct_risk.parameters()),fusion=list(self.fusion.parameters()))


class RiskView(torch.nn.Module):
    def __init__(self,model,index):
        super().__init__();self.model=model;self.index=index
    def forward(self,ct,pa):return self.model(ct,pa)[self.index]
