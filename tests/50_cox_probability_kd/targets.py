"""Frozen inference of the existing joint PAMT teacher; no new teacher fit."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/49_stratified_cox'))
from common import *
import joblib
from probability import fit_baseline,log_bins

def teacher_targets(c,x,bags,fold,idx,evaluate,phase,folder,device):
 folder.mkdir(parents=True,exist_ok=True);cache=folder/f'teacher_{phase}.npz';auditfile=folder/f'teacher_{phase}_audit.json';source=ROOT/'tests/47_learning_curve/private'/f'fold_{fold}/n100/teacher';ck=source/('select' if phase=='select' else 'refit')/'model.pt'
 if cache.exists():
  audit=json.loads(auditfile.read_text());assert audit['checkpoint_sha256']==sha(ck) and audit['fit_indices']==idx.tolist() and audit['evaluated_indices']==evaluate.tolist()
  return dict(np.load(cache))
 ct,scale=prepared(x,idx);model=build('teacher',x.shape[1],radiomics_feature_groups(list(x.columns),'class')).to(device);model.load_state_dict(torch.load(ck,map_location=device,weights_only=True))
 for p in model.parameters():p.requires_grad_(False)
 call=lambda net,ii,dev:forward(net,'teacher',ct,bags,ii,dev)
 allowed=np.r_[idx,evaluate];risk=np.full(len(c),np.nan);risk[allowed]=raw_predict(model,call,allowed,device)
 base=fit_baseline(risk[idx],c.iloc[idx].time.to_numpy(),c.iloc[idx].event.to_numpy());lp=np.full((len(c),3),np.nan)
 lp[allowed]=log_bins(torch.tensor(risk[allowed]),base).numpy()
 if phase=='refit':
  saved=pd.read_csv(source/'predictions.csv',dtype={'patient_id':str}).set_index('patient_id').loc[c.case_id]
  np.testing.assert_allclose(risk,saved.risk,rtol=1e-4,atol=2e-5)
  oldscale=joblib.load(source/'scaler.joblib');np.testing.assert_allclose(scale.transform(x),oldscale.transform(x),rtol=1e-6,atol=1e-6)
 np.savez(cache,risk=risk,logp=lp);dump(auditfile,dict(checkpoint=str(ck),checkpoint_sha256=sha(ck),fit_indices=idx.tolist(),evaluated_indices=evaluate.tolist(),baseline_origin=base[0],baseline_at_origin=base[1].tolist(),teacher='joint PAMT10, same architecture; test47 inner-selected, not historical outer-selected',targets='in-sample on teacher refit-training pool; not OOF',no_unimodal_initialization=True))
 del model;torch.cuda.empty_cache();return dict(risk=risk,logp=lp)
