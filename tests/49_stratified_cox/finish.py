from common import *

def main():
 c,*_=data();rows=[];pairs=[]
 for fold in range(5):
  root=HERE49/'private'/f'fold_{fold}';assert (root/'complete.json').exists();tr,va,_,_=fold_plan(c,fold)
  for kind in ['pa','ct','teacher']:
   for arm in ['ordinary','stratified']:
    dest=root/kind/arm;assert (dest/'complete.json').exists();f=pd.read_csv(dest/'metrics.csv');p=pd.read_csv(dest/'predictions.csv',dtype={'patient_id':str});cond=pd.read_csv(dest/'conditional_metrics.csv')
    for split,idx in [('train',tr),('val',va)]:
     d=p[p.split.eq(split)];assert d.patient_id.is_unique and set(d.patient_id)==set(c.iloc[idx].case_id);ref=c.set_index('case_id').loc[d.patient_id];assert np.array_equal(d.event,ref.event) and np.allclose(d.time,ref.time)
     expected=metrics(d.risk.to_numpy(),ref,c.iloc[tr]);saved=f[f.split.eq(split)].iloc[0]
     for k,v in expected.items():assert abs(saved[k]-v)<1e-6
     expected=conditional_pairs(d.risk.to_numpy(),ref);saved=cond[cond.split.eq(split)].iloc[0]
     for k,v in expected.items():
      if v is not None:assert abs(saved[k]-v)<1e-6
    rows.extend(f.assign(model=kind,arm=arm).to_dict('records'));pairs.extend(cond.assign(model=kind,arm=arm,fold=fold).to_dict('records'))
 out=HERE49/'results';out.mkdir(exist_ok=True);f=pd.DataFrame(rows);p=pd.DataFrame(pairs);assert len(f)==60 and len(p)==60
 f.to_csv(out/'fold_metrics.csv',index=False);p.to_csv(out/'conditional_metrics.csv',index=False);f.groupby(['model','arm','split'])[['cindex','EE','EC','auc_36m','auc_60m']].agg(['mean','std']).to_csv(out/'summary.csv');p.groupby(['model','arm','split'])[['within_cindex','within_EE','within_EC','cross_cindex','cross_EE','cross_EC']].agg(['mean','std']).to_csv(out/'conditional_summary.csv')
 comparison=[]
 for kind in ['pa','ct','teacher']:
  d=p[(p.model==kind)&p.split.eq('val')].pivot(index='fold',columns='arm',values='within_cindex');delta=d.stratified-d.ordinary;comparison.append(dict(model=kind,within_delta=float(delta.mean()),positive_folds=int((delta>0).sum())))
 pd.DataFrame(comparison).to_csv(out/'paired_fold_differences.csv',index=False)
 text='# Collection-stratified Cox intervention\n\nBoth arms use identical128-person batches and within-batch STOP selection. Collection labels are not verified technical domains. Stratified loss does not identify arbitrary cross-stratum offsets; global raw-risk metrics are secondary. Single-seed exploratory five-fold comparison.\n\n'+f[f.split.eq('val')].groupby(['model','arm'])[['cindex','EE','EC','auc_36m','auc_60m']].mean().to_markdown(floatfmt='.4f')+'\n\n'+p[p.split.eq('val')].groupby(['model','arm'])[['within_cindex','within_EE','within_EC','cross_cindex','cross_EE','cross_EC']].mean().to_markdown(floatfmt='.4f')+'\n'
 (out/'report.md').write_text(text);dump(out/'verification.json',dict(complete=True,patients=721,events=251,folds=5,models=3,arms=2,rows=60))
if __name__=='__main__':main()
