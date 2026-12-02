from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/46_batch_analysis'))
from shared import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE47=Path(__file__).resolve().parent

def main():
 c,*_=data();rows=[]
 for fold in range(5):
  root=HERE47/'private'/f'fold_{fold}';assert (root/'complete.json').exists();old=set()
  for n in [25,50,75,100]:
   folder=root/f'n{n:03d}';part=json.loads((folder/'selection_split.json').read_text());tr=part['train'];va=part['outer_val'];assert old<=set(tr);old=set(tr);assert not set(tr)&set(va);assert set(va)==set(np.flatnonzero(c.split.eq(fold)));assert len(tr)==round(len(c[c.split.ne(fold)])*n/100)
   for k in ['ridge','pa','ct','teacher']:
    p=folder/k;assert (p/'complete.json').exists();z=pd.read_csv(p/'predictions.csv',dtype={'patient_id':str});table=pd.read_csv(p/'metrics.csv')
    for split,idx in [('train',tr),('val',va)]:
     pp=z[z.split.eq(split)];assert pp.patient_id.is_unique and set(pp.patient_id)==set(c.iloc[idx].case_id);ref=c.set_index('case_id').loc[pp.patient_id];assert np.array_equal(pp.event,ref.event) and np.allclose(pp.time,ref.time)
     out=metrics(pp.risk.to_numpy(),ref,c.iloc[tr]);saved=table[table.split.eq(split)].iloc[0]
     for key,v in out.items():assert abs(saved[key]-v)<1e-6
    rows.extend(table.to_dict('records'))
 out=HERE47/'results';out.mkdir(exist_ok=True);f=pd.DataFrame(rows);assert len(f)==160;f.to_csv(out/'fold_metrics.csv',index=False);keys=['cindex','EE','EC','auc_36m','auc_60m'];summary=f.groupby(['model','percent','split'])[keys].agg(['mean','std']);summary.to_csv(out/'summary.csv')
 for metric in ['cindex','EE']:
  fig,ax=plt.subplots()
  for name,p in f[f.split.eq('val')].groupby('model'):
   g=p.groupby('percent')[metric].agg(['mean','std']);ax.errorbar(g.index,g['mean'],yerr=g['std'],marker='o',capsize=3,label=name)
  ax.set(xlabel='Outer training patients (%)',ylabel=metric);ax.legend();fig.savefig(out/f'learning_curve_{metric}.png',dpi=180);plt.close(fig)
 text='# Training-size learning curves\n\nFixed v8 validation patients, nested jointly stratified subsets; one sampling seed. Neural STOP selection and new subset refits; Ridge train-only3fold alpha selection. Error bars are fold SD, not independent-patient confidence intervals. Updates per epoch differ with training size and are saved.\n\n'+f[f.split.eq('val')].groupby(['model','percent'])[keys].mean().to_markdown(floatfmt='.4f')+'\n'
 (out/'report.md').write_text(text);dump(out/'verification.json',dict(complete=True,patients=721,events=251,folds=5,models=4,sizes=4,metric_rows=160))
if __name__=='__main__':main()
