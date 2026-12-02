import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/49_stratified_cox'))
from common import *
from probability import log_bins
HERE50=Path(__file__).resolve().parent
NAMES=['cox_only','mse10','listwise10_T8','probability_kl1','probability_kl10','teacher_reference']

def main():
 c,*_=data();rows=[]
 for fold in range(5):
  root=HERE50/'private'/f'fold_{fold}';assert (root/'complete.json').exists();tr,va,_,_=fold_plan(c,fold)
  for name in NAMES:
   dest=root/name;assert (dest/'complete.json').exists();f=pd.read_csv(dest/'metrics.csv');p=pd.read_csv(dest/'predictions.csv',dtype={'patient_id':str});z=np.load(dest/'survival_predictions.npz')
   for split,idx in [('train',tr),('val',va)]:
    d=p[p.split.eq(split)];assert d.patient_id.is_unique and set(d.patient_id)==set(c.iloc[idx].case_id);ref=c.set_index('case_id').loc[d.patient_id];assert np.array_equal(d.event,ref.event) and np.allclose(d.time,ref.time)
    expected=pair_metrics(d.risk.to_numpy(),ref.time,ref.event);saved=f[f.split.eq(split)].iloc[0]
    for k,v in expected.items():assert abs(saved[k]-v)<1e-6
    s=z[f'{split}_survival'];assert np.isfinite(s).all() and (s>=0).all() and (s<=1).all() and (np.diff(s,axis=1)<=1e-10).all()
   rows.extend(f.assign(variant=name,fold=fold).to_dict('records'))
 out=HERE50/'results';out.mkdir(exist_ok=True);f=pd.DataFrame(rows);assert len(f)==60;f.to_csv(out/'fold_metrics.csv',index=False)
 losskeys=['objective_loss','kd_loss_eval_full','probability_KL_to_teacher','total_loss_eval_full'];f.groupby(['variant','split'])[losskeys].agg(['mean','std']).to_csv(out/'loss_components.csv')
 keys=['cindex','EE','EC','auc_36m','auc_60m','Brier_36m','Brier_60m','IBS_6_60','Antolini_60m'];f.groupby(['variant','split'])[keys].agg(['mean','std']).to_csv(out/'summary.csv')
 differences=[]
 for name in NAMES:
  if name in ['cox_only','teacher_reference']:continue
  for reference in ['cox_only','mse10','listwise10_T8']:
   if name==reference:continue
   d=f[f.split.eq('val')].pivot(index='fold',columns='variant',values='cindex');delta=d[name]-d[reference];differences.append(dict(variant=name,reference=reference,delta=float(delta.mean()),positive_folds=int((delta>0).sum())))
 pd.DataFrame(differences).to_csv(out/'paired_fold_differences.csv',index=False)
 text='# Cox survival-probability KL distillation\n\nSame internally-selected joint PAMT10 teacher for all students. New student initialization, same FIT/STOP and full refit protocol. Each model has its own train-only Breslow baseline; the student baseline is refreshed each epoch and detached. Probability bins at24/60 re-express one scalar risk and do not add teacher information. Teacher training targets are in-sample, not OOF; innerSTOP also selected the existing teacher; Outer Val never selects models. Repeated-cohort and one-seed limits remain. Historical outer-selected teacher .757 is not the matched reference here.\n\n'+f[f.split.eq('val')].groupby('variant')[keys].mean().to_markdown(floatfmt='.4f')+'\n'
 (out/'report.md').write_text(text);dump(out/'verification.json',dict(complete=True,patients=721,events=251,folds=5,student_variants=5,teacher_reference=1,rows=60))
if __name__=='__main__':main()
