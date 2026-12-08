"""In-epoch validation scale measurements and frozen input/path interventions."""
from pathlib import Path
import numpy as np,pandas as pd,torch
from models import drain_stats
from visualization.survival_plots import fold_metrics


class ValidationDiagnostics:
    def __init__(self,loader,model,path):
        self.loader=loader;self.model=model;self.path=Path(path);self.rows=[]

    def __iter__(self):
        self.model.diagnostics=[];self.model.collect=True
        try:
            yield from self.loader
            self.rows.append(dict(epoch=len(self.rows)+1,**drain_stats(self.model)))
            pd.DataFrame(self.rows).to_csv(self.path,index=False)
        finally:
            self.model.collect=False;self.model.diagnostics=[]


def diagnose(model,train_loader,val_loader,destination):
    model.eval();rows=[];scales=[]
    for mask in (None,'ct_input','pa_input','direct_pa','guided_ct'):
        model.mask=mask;frames={}
        for split,loader in [('train',train_loader),('val',val_loader)]:
            model.collect=mask is None;model.diagnostics=[]
            risk=[];times=[];events=[];ids=[]
            with torch.no_grad():
                for ct,pa,event,time,case_id in loader:
                    risk.extend(model(ct.cuda(),pa.cuda())[0].cpu().tolist())
                    times.extend(time.tolist());events.extend(event.tolist());ids.extend(case_id)
            frames[split]=pd.DataFrame({'case_id':ids,'dfs.month':times,'dfs.status':events,'risk_score':risk})
            if mask is None:scales.append(dict(split=split,**drain_stats(model)))
        # Preserve the main evaluator's float32 CSV formatting for exact metric agreement.
        for split,df in frames.items():
            df['dfs.month']=df['dfs.month'].astype(np.float32);df['risk_score']=df['risk_score'].astype(np.float32)
            private=Path(destination)/'private';private.mkdir(exist_ok=True)
            f=private/f'{mask or "full"}_{split}_predictions.csv';df.to_csv(f,index=False)
            frames[split]=pd.read_csv(f,dtype={'case_id':str})
        _,metrics=fold_metrics(frames['train'],frames['val'],(36.,60.))
        rows.append(dict(mask=mask or 'full',**{k:metrics[k] for k in
                    ['train_cindex','val_cindex','auc_36m','auc_60m']}))
    model.mask=None;model.collect=False;model.diagnostics=[]
    pd.DataFrame(scales).to_csv(Path(destination)/'feature_scales.csv',index=False)
    frame=pd.DataFrame(rows);base=frame.iloc[0]
    for k in ['train_cindex','val_cindex','auc_36m','auc_60m']:frame[f'delta_{k}']=frame[k]-base[k]
    frame.to_csv(Path(destination)/'interventions.csv',index=False)
