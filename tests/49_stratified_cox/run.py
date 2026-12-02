import argparse
import joblib
from common import *
from losses import stratified_cox

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,required=True,choices=range(5));ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('GPU required')
 torch.set_num_threads(1);device=torch.device('cuda:0');c,u,x,bags=data();tr,va,fit,stop=fold_plan(c,a.fold);groups=radiomics_feature_groups(list(x.columns),'class');batch=torch.tensor(pd.Categorical(c.source_batch).codes,device=device);times=torch.tensor(c.time.to_numpy(),device=device,dtype=torch.float32);events=torch.tensor(c.event.to_numpy(),device=device)
 root=HERE49/('smoke' if a.smoke else 'private')/f'fold_{a.fold}';root.mkdir(parents=True,exist_ok=True)
 dump(root/'split.json',dict(train=tr.tolist(),val=va.tolist(),fit=fit.tolist(),stop=stop.tolist()))
 for kind in ['pa','ct','teacher']:
  for arm in ['ordinary','stratified']:
   dest=root/kind/arm
   if (dest/'complete.json').exists():continue
   chosen=None
   for phase,idx,held in [('select',fit,stop),('refit',tr,None)]:
    ct,scale=prepared(x,idx);seed_everything(123);model=build(kind,x.shape[1],groups).to(device);call=lambda net,ii,dev:forward(net,kind,ct,bags,ii,dev)
    def objective(out,ii):
     risk,alignment=out if isinstance(out,tuple) else (out,None)
     loss=stratified_cox(risk,times[ii],events[ii],batch[ii]) if arm=='stratified' else cox_loss(risk,times[ii],events[ii]);total=loss+10*alignment if kind=='teacher' else loss
     parts={'survival_loss':loss,'total_loss':total}
     if kind=='teacher':parts['alignment_loss']=alignment
     return total,parts
    selector=lambda r,ii:conditional_pairs(r,c.iloc[ii])['within_cindex']
    model,info=fit_new(model,call,c,idx,dest/phase,device,objective,epochs=(1 if a.smoke else 30) if phase=='select' else chosen,stop=held,group_size=128,selector=selector)
    if phase=='select':chosen=info['selected_epoch'];del model;continue
    rtr=raw_predict(model,call,tr,device);rva=raw_predict(model,call,va,device);joblib.dump(scale,dest/'scaler.joblib');save_risks(dest,kind,a.fold,c,tr,va,rtr,rva,dict(arm=arm,selected_epoch=chosen,optimizer_steps=info['selected_budget_steps']))
    pairrows=[];batchrows=[]
    for split,ii,r in [('train',tr,rtr),('val',va,rva)]:
     pairrows.append(dict(split=split,**conditional_pairs(r,c.iloc[ii])))
     for b in c.source_batch.unique():
      values=r[c.iloc[ii].source_batch.eq(b).to_numpy()]
      if len(values):batchrows.append(dict(split=split,batch=b,n=len(values),risk_mean=float(values.mean()),risk_sd=float(values.std())))
    pd.DataFrame(pairrows).to_csv(dest/'conditional_metrics.csv',index=False);pd.DataFrame(batchrows).to_csv(dest/'batch_risk_summary.csv',index=False);dump(dest/'config.json',dict(kind=kind,arm=arm,selection='inner STOP within-main-batch comparable-pair concordance for BOTH arms',**info));del model;torch.cuda.empty_cache()
 dump(root/'complete.json',dict(fold=a.fold,models=3,arms=2,smoke_only=a.smoke))
if __name__=='__main__':main()
