"""Validate complete studies and write numerical reports; never publish automatically."""
from support import *

def main():
 output=HERE/'results';output.mkdir(exist_ok=True);rows=[];quality=[]
 c,_,_=inputs()
 for study,base,arms in [('A',HERE/'private/A',['A0','A1','A2','A3','A4']),('B',HERE/'private/BC',['B0','B1','B2','B3','B4'])]:
  for fold in range(5):
   dest=base/f'fold_{fold}';assert (dest/'complete.json').exists(),str(dest)
   for arm in arms:
    p=dest/arm;pred=pd.read_csv(p/'predictions.csv',dtype={'patient_id':str});table=pd.read_csv(p/'metrics.csv')
    for split in ['train','val']:
     pp=pred[pred.split.eq(split)];expected=c[c.split.eq(fold) if split=='val' else c.split.ne(fold)]
     assert pp.patient_id.is_unique and set(pp.patient_id)==set(expected.case_id)
     assert np.all(pp.fold==fold)
     ref=c.set_index('case_id').loc[pp.patient_id];assert np.array_equal(pp.event,ref.event) and np.allclose(pp.time,ref.time)
     out=metrics(pp.risk.to_numpy(),ref,c[c.split.ne(fold)]);saved=table[table.split.eq(split)].iloc[0]
     for key,value in out.items():assert abs(value-saved[key])<1e-6,(study,arm,fold,key)
    rows.extend(table.assign(study=study).to_dict('records'))
 for fold in range(5):
  dest=HERE/'private/BC'/f'fold_{fold}'/'C';assert (dest/'complete.json').exists();quality.append(pd.read_csv(dest/'recovery_quality.csv'))
  for p in dest.glob('*/metrics.csv'):
   table=pd.read_csv(p);pred=pd.read_csv(p.parent/'predictions.csv',dtype={'patient_id':str})
   for split in ['train','val']:
    pp=pred[pred.split.eq(split)];expected=c[c.split.eq(fold) if split=='val' else c.split.ne(fold)]
    assert pp.patient_id.is_unique and set(pp.patient_id)==set(expected.case_id) and np.all(pp.fold==fold)
    ref=c.set_index('case_id').loc[pp.patient_id];assert np.array_equal(pp.event,ref.event) and np.allclose(pp.time,ref.time)
    recomputed=metrics(pp.risk.to_numpy(),ref,c[c.split.ne(fold)]);saved=table[table.split.eq(split)].iloc[0]
    for key,value in recomputed.items():assert abs(value-saved[key])<1e-6
   rows.extend(table.assign(study='C').to_dict('records'))
 table=pd.DataFrame(rows);table.to_csv(output/'fold_metrics.csv',index=False)
 keys=['cindex','EE','EC','auc_36m','auc_60m','cox_loss'];summary=table.groupby(['study','arm','split'])[keys].agg(['mean','std']);summary.to_csv(output/'summary.csv')
 q=pd.concat(quality);q.to_csv(output/'recovery_quality.csv',index=False)
 report='# 共享原型、固定Offset与增量恢复\n\n所有五折完成且患者、标签及指标复算通过。完整限制见README。\n\n'
 for study in ['A','B','C']:
  report+=f'## {study}\n\n'+table[(table.study==study)&(table.split=='val')].groupby('arm')[keys].mean().to_markdown(floatfmt='.4f')+'\n\n'
 report+='## 风险恢复\n\n'+q.groupby(['target','split'])[['r2','spearman','rmse']].mean().to_markdown(floatfmt='.4f')+'\n'
 (output/'report.md').write_text(report)
 # Paired within-fold patient bootstrap, conditional on fixed learned models.
 comparisons=[];rng=np.random.default_rng(123)
 comparisons_to_run=[('A',HERE/'private/A','A0',['A1','A2','A3','A4']),('B',HERE/'private/BC','B0',['B1','B2','B3','B4']),('C',HERE/'private/BC','C0_crossfit_CT',['C4_CT_plus_predicted_delta','C5_DFS_Ridge_Cox_plus_CT','self_recovery_plus_CT','whole_recovery_plus_CT'])]
 comparisons_to_run += [('A',HERE/'private/A',ref,['A4']) for ref in ['A1','A2','A3']]
 comparisons_to_run += [('B',HERE/'private/BC',ref,['B4']) for ref in ['B1','B2','B3']]
 comparisons_to_run += [('C',HERE/'private/BC',ref,['C4_CT_plus_predicted_delta']) for ref in ['C5_DFS_Ridge_Cox_plus_CT','self_recovery_plus_CT','whole_recovery_plus_CT']]
 for study,base,ref,arms in comparisons_to_run:
  pairs=[]
  for fold in range(5):
   root=base/f'fold_{fold}';root=root/'C' if study=='C' else root
   refp=pd.read_csv(root/ref/'predictions.csv',dtype={'patient_id':str}).query("split=='val'").set_index('patient_id')
   pairs.append((refp,{a:pd.read_csv(root/a/'predictions.csv',dtype={'patient_id':str}).query("split=='val'").set_index('patient_id').loc[refp.index] for a in arms}))
  for arm in arms:
   true=[];boot=[]
   for p,v in pairs:true.append(pair_metrics(v[arm].risk,p.time,p.event)['cindex']-pair_metrics(p.risk,p.time,p.event)['cindex'])
   for repeat in range(500):
    diffs=[]
    for p,v in pairs:
     ix=rng.integers(len(p),size=len(p));pp=p.iloc[ix];aa=v[arm].iloc[ix]
     try:diffs.append(pair_metrics(aa.risk,pp.time,pp.event)['cindex']-pair_metrics(pp.risk,pp.time,pp.event)['cindex'])
     except ValueError:continue
    if len(diffs)==5:boot.append(np.mean(diffs))
   lo,hi=np.quantile(boot,[.025,.975]);comparisons.append(dict(study=study,arm=arm,reference=ref,delta=float(np.mean(true)),lower=float(lo),upper=float(hi),positive_folds=int(np.sum(np.array(true)>0))))
 pd.DataFrame(comparisons).to_csv(output/'paired_comparisons.csv',index=False)
 dump(output/'verification.json',dict(complete=True,patients=721,events=251,folds=5,bootstrap=500,interpretation='conditional fixed-model intervals; repeated cohort exploration; no training/selection uncertainty',pushed=False))
if __name__=='__main__':main()
