"""Frozen Q-only controls: preserve independent PA and patient CT K/V."""
from unittest.mock import patch
import torch
from scipy.stats import spearmanr
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv
from protocol import *
from models import MatchedTeacher
from inference import subgroup


def query_override(mha,mode,fixed=None):
    original=mha.forward
    def forward(query,key,value,need_weights=True,**kwargs):
        if mha.training:raise RuntimeError('Frozen eval controls only')
        replacement=query.mean(1,keepdim=True) if mode=='patient_mean' else fixed
        return original(replacement.expand_as(query),key,value,need_weights=need_weights,**kwargs)
    return forward


def run():
    from dataset import RadiomicsPaDataset
    if not torch.cuda.is_available():raise RuntimeError('GPU required for query controls')
    torch.set_num_threads(1);c,x,groups=inputs();rows=[]
    for fold in range(5):
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold))
        data=RadiomicsPaDataset(c,x,tr)
        yt=Surv.from_arrays(c.iloc[tr].event.astype(bool),c.iloc[tr].time)
        yv=Surv.from_arrays(c.iloc[va].event.astype(bool),c.iloc[va].time)
        for variant,src in SOURCES.items():
            checkpoint=Path(src['checkpoints'])/f'fold_{fold}'
            cfg=yaml.safe_load((checkpoint/'model_config.yaml').read_text())
            model=MatchedTeacher(variant=variant,**cfg).cuda().eval().requires_grad_(False)
            model.load_state_dict(torch.load(checkpoint/'best_model.pth',map_location='cuda',weights_only=True))
            with torch.no_grad():
                total=torch.zeros(1,1,256,device='cuda');count=0
                for start in range(0,len(tr),32):
                    ids=tr[start:start+32]
                    pa=torch.stack([data.path_features[i] for i in ids]).cuda()
                    patches=model.pa_branch(pa,return_patch_features=True)[-1]
                    q=model.pa_projection(patches)
                    total+=q.sum((0,1),keepdim=True);count+=q.shape[0]*q.shape[1]
                fixed=total/count
                risks={mode:[] for mode in ['full','patient_mean','fixed_train_mean']}
                for i in va:
                    ct,pa,_,_,_=data[i];ct=ct.unsqueeze(0).cuda();pa=pa.unsqueeze(0).cuda()
                    risks['full'].append(float(model(ct,pa)[0].item()))
                    for mode in ['patient_mean','fixed_train_mean']:
                        with patch.object(model.coattn,'forward',query_override(model.coattn,mode,fixed)):
                            risks[mode].append(float(model(ct,pa)[0].item()))
            ref=pd.read_csv(Path(src['results'])/f'fold_{fold}/val_predictions.csv',dtype={'case_id':str}).set_index('case_id')
            expected=ref.loc[c.iloc[va].case_id].risk_score.to_numpy()
            np.testing.assert_allclose(risks['full'],expected,atol=2e-4,rtol=2e-4)
            for mode,r in risks.items():
                r=np.asarray(r);row=dict(variant=variant,fold=fold,mode=mode,
                    **subgroup(r,c.iloc[va].time.to_numpy(),c.iloc[va].event.to_numpy()),
                    spearman_vs_full=float(spearmanr(r,risks['full']).statistic))
                for month in [36,60]:row[f'auc_{month}m']=float(cumulative_dynamic_auc(yt,yv,r,[month])[0][0])
                rows.append(row)
            p=HERE/'private/query_controls'/variant/f'fold_{fold}.npz';p.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(p,**{k:np.asarray(v) for k,v in risks.items()},fixed_query=fixed.cpu().numpy())
            del model;torch.cuda.empty_cache()
    d=pd.DataFrame(rows);d.to_csv(HERE/'query_controls_by_fold.csv',index=False)
    d.groupby(['variant','mode']).mean(numeric_only=True).drop(columns='fold').to_csv(HERE/'query_controls_summary.csv')


if __name__=='__main__':run()
