"""Frozen multimodal teachers: replace Q only, or uniformize CT readout."""
import importlib.util
from unittest.mock import patch
import joblib,torch
from protocol import *
from metrics import scores,change
from model.radiomics import RadiomicsTeacher

# Reuse the verified Test58 uniform readout without importing its run state.
_spec=importlib.util.spec_from_file_location('test58_readout',ROOT/'tests/58_teacher_information_path/models.py')
_readout=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_readout)


def query_override(mha,mode,fixed):
    original=mha.forward
    def forward(query,key,value,**kwargs):
        if mha.training:raise RuntimeError('Frozen eval diagnostic only')
        q=query.mean(1,keepdim=True) if mode=='patient_mean' else fixed
        return original(q.expand_as(query),key,value,**kwargs)
    return forward


def run_fold(fold,data,c):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));rows=[];checks=[]
    for variant,src in SOURCES.items():
        ck=Path(src['checkpoints'])/f'fold_{fold}'
        cfg=yaml.safe_load((ck/'model_config.yaml').read_text())
        m=RadiomicsTeacher(**cfg).cuda().eval().requires_grad_(False)
        m.load_state_dict(torch.load(ck/'best_model.pth',map_location='cuda',weights_only=True))
        stored=joblib.load(ck/'preprocessor.joblib').named_steps['scale'];current=data.preprocessor.named_steps['scale']
        np.testing.assert_array_equal(stored.mean_,current.mean_);np.testing.assert_array_equal(stored.scale_,current.scale_)
        with torch.no_grad():
            total=torch.zeros(1,1,256,device='cuda');count=0
            for start in range(0,len(tr),32):
                ids=tr[start:start+32];pa=torch.stack([data.path_features[i] for i in ids]).cuda()
                q=m.pa_projection(m.pa_branch(pa,return_patch_features=True)[-1])
                total+=q.sum((0,1),keepdim=True);count+=q.shape[0]*q.shape[1]
            fixed=total/count
            for split,indices in [('train',tr),('val',va)]:
                risks={mode:[] for mode in ['full','patient_mean','fixed_train_mean','uniform']}
                for start in range(0,len(indices),32):
                    ids=indices[start:start+32];ct=data.features[ids].cuda();pa=torch.stack([data.path_features[i] for i in ids]).cuda()
                    risks['full'].extend(m(ct,pa)[0].cpu().numpy())
                    for mode in ['patient_mean','fixed_train_mean','uniform']:
                        override=_readout.uniform_forward(m.coattn) if mode=='uniform' else query_override(m.coattn,mode,fixed)
                        with patch.object(m.coattn,'forward',override):risks[mode].extend(m(ct,pa)[0].cpu().numpy())
                risks={mode:np.asarray(v) for mode,v in risks.items()};ref=c.iloc[indices]
                original=pd.read_csv(Path(src['results'])/f'fold_{fold}/{split}_predictions.csv',dtype={'case_id':str}).set_index('case_id')
                expected=original.loc[ref.case_id].risk_score.to_numpy()
                np.testing.assert_allclose(risks['full'],expected,atol=2e-4,rtol=2e-4)
                for mode,r in risks.items():
                    rows.append(dict(variant=variant,fold=fold,split=split,mode=mode,
                                     **scores(r,ref,c.iloc[tr]),**change(risks['full'],r,ref)))
                checks.append(dict(variant=variant,split=split,fold=fold,
                                   replay_max_abs_error=float(np.max(np.abs(risks['full']-expected)))))
                out=HERE/'private/interventions'/variant;out.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(out/f'fold_{fold}_{split}.npz',**risks,
                    case_ids=ref.case_id.to_numpy(dtype=str),time=ref.time.to_numpy(),event=ref.event.to_numpy())
        del m;torch.cuda.empty_cache()
        print('FROZEN COMPLETE',variant,fold,'Train+Val',flush=True)
    out=HERE/'interventions';out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/f'fold_{fold}.csv',index=False)
    dump(out/f'fold_{fold}_verification.json',checks)
