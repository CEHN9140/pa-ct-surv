from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/46_batch_analysis'))
from shared import *
HERE48=Path(__file__).resolve().parent

def main():
 c,*_=data();rows=[];cal=[]
 for fold in range(5):
  root=HERE48/'private'/f'fold_{fold}';assert (root/'complete.json').exists()
  for kind in ['pa','ct']:
   for arm in ['C0','C1','C2','C3']:
    p=root/kind/arm;assert (p/'complete.json').exists();z=pd.read_csv(p/'predictions.csv',dtype={'patient_id':str});f=pd.read_csv(p/'metrics.csv');cfg=json.loads((p/'config.json').read_text())
    for split in ['train','val']:
     idx=np.flatnonzero(c.split.ne(fold) if split=='train' else c.split.eq(fold));pp=z[z.split.eq(split)];assert pp.patient_id.is_unique and set(pp.patient_id)==set(c.iloc[idx].case_id);ref=c.set_index('case_id').loc[pp.patient_id];assert np.array_equal(pp.event,ref.event) and np.allclose(pp.time,ref.time)
     expected=pair_metrics(pp.risk.to_numpy(),ref.time,ref.event);saved=f[f.split.eq(split)].iloc[0]
     for k,v in expected.items():assert abs(v-saved[k])<1e-6
     assert np.isfinite(f.select_dtypes('number')).all().all() and pp[['S36','S60']].ge(0).all().all() and pp[['S36','S60']].le(1).all().all() and (pp.S36>=pp.S60).all()
    rows.extend(f.assign(model=kind,objective=arm,fold=fold,selected_epoch=cfg['selected_epoch'],optimizer_steps=cfg['selected_budget_steps']).to_dict('records'));cal.append(pd.read_csv(p/'calibration.csv').assign(model=kind,objective=arm,fold=fold))
 out=HERE48/'results';out.mkdir(exist_ok=True);f=pd.DataFrame(rows);assert len(f)==80;f.to_csv(out/'fold_metrics.csv',index=False);pd.concat(cal).to_csv(out/'calibration.csv',index=False)
 keys=['cindex','EE','EC','auc_36m','auc_60m','Brier_36m','Brier_60m','IBS_6_60','Antolini_60m','objective_loss'];f.groupby(['model','objective','split'])[keys].agg(['mean','std']).to_csv(out/'summary.csv')
 report='# Survival-objective controls\n\nIdentical PA/CT bodies, new initialization, fixed24/60month cuts; innerSTOP selection then full training refit. All ranking scores are negative RMST0-60; probability metrics use train-only calibration/censoring. C0/C1 differ in optimizer updates as well as risk sets; no pure batch causal claim. C2/C3 share the exact PCH likelihood and initial functions; they differ in time-specific risk freedom. Cox and PCH raw loss values have different meanings/scales.\n\n'+f[f.split.eq('val')].groupby(['model','objective'])[keys].mean().to_markdown(floatfmt='.4f')+'\n'
 (out/'report.md').write_text(report);dump(out/'verification.json',dict(complete=True,patients=721,events=251,folds=5,modalities=2,objectives=4,metric_rows=80))
if __name__=='__main__':main()
