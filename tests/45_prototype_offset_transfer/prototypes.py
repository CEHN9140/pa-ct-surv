"""A0-A4 on full raw UNI; shared prototypes are fitted on Outer Train only."""
import argparse,json,time
import joblib,numpy as np,pandas as pd,torch
from sklearn.cluster import MiniBatchKMeans
from sksurv.util import Surv
from support import *
from dataset import load_path_feature
from model.abmil_cox import ABMIL
from networks import PrototypeRisk

def representations(bags,train,dest):
 dest.mkdir(parents=True,exist_ok=True)
 if (dest/'representations.npz').exists():
  meta=json.loads((dest/'prototype_fit.json').read_text());assert meta['training_indices']==list(map(int,train))
  z=np.load(dest/'representations.npz');return tuple(torch.from_numpy(z[k]) for k in ['proportions','residuals','mask'])
 rng=np.random.default_rng(123)
 sampled=np.concatenate([bag.numpy()[rng.choice(len(bag),min(128,len(bag)),replace=False)] for i,bag in enumerate(bags) if i in set(train)])
 km=MiniBatchKMeans(n_clusters=16,random_state=123,batch_size=2048,n_init=3,max_iter=100,reassignment_ratio=.01).fit(sampled)
 joblib.dump(km,dest/'kmeans.joblib');centers=km.cluster_centers_;props=[];residuals=[];masks=[]
 for i,bag in enumerate(bags):
  x=bag.numpy();labels=km.predict(x);p,h,m=summarize_bag(x,labels,centers)
  np.testing.assert_allclose((p[:,None]*(h+centers)).sum(0),x.mean(0),atol=1e-4,rtol=1e-4)
  props.append(p);residuals.append(h);masks.append(m)
  np.save(dest/f'assignments_{i:03d}.npy',labels.astype(np.int16))
 props=np.stack(props);residuals=np.stack(residuals);masks=np.stack(masks)
 np.savez(dest/'representations.npz',proportions=props,residuals=residuals,mask=masks,centers=centers)
 dump(dest/'prototype_fit.json',dict(training_indices=np.asarray(train).tolist(),k=16,balanced_cap=128,sampled_patches=len(sampled),dimension=1024,input='raw UNI, Euclidean; no L2/standardization/PCA',max_iter=100,batch_size=2048,n_init=3,seed=123,empty_patient_groups=int((~masks).sum())))
 return torch.from_numpy(props),torch.from_numpy(residuals),torch.from_numpy(masks)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('GPU required')
 torch.set_num_threads(1);device=torch.device('cuda:0');cohort,uni,x=inputs();start=time.monotonic()
 print('A: loading721 full UNI bags',flush=True);bags=[load_path_feature(p,1024) for p in uni.pa_path]
 assert all(len(b)>0 and b.shape[1]==1024 and torch.isfinite(b).all() for b in bags)
 mean=np.stack([b.mean(0).numpy() for b in bags]);print('A: loaded patches',sum(map(len,bags)),flush=True)
 base=HERE/('smoke/A' if args.smoke else 'private/A');base.mkdir(parents=True,exist_ok=True)
 np.save(base/'uni_global_mean.npy',mean);uni.to_csv(base/'cohort_manifest.csv',index=False)
 for fold in ([0] if args.smoke else range(5)):
  tr=np.flatnonzero(cohort.split.ne(fold));va=np.flatnonzero(cohort.split.eq(fold));dest=base/f'fold_{fold}'
  if (dest/'complete.json').exists():continue
  p,h,mask=representations(bags,tr,dest/'prototypes')
  if args.smoke:
   from sklearn.model_selection import train_test_split
   tr,_=train_test_split(tr,train_size=64,random_state=123,stratify=cohort.iloc[tr].event)
  for arm,values in [('A1',mean),('A2',p.numpy())]:
   model,alpha,audit=fit_probe(values[tr],Surv.from_arrays(cohort.iloc[tr].event.to_numpy(bool),cohort.iloc[tr].time.to_numpy()),'cox',cohort.iloc[tr].event,alpha_grid=[10000.] if args.smoke else None)
   folder=dest/arm;folder.mkdir(exist_ok=True);joblib.dump(model,folder/'reader.joblib');dump(folder/'reader_selection.json',dict(alpha=alpha,candidates=audit))
   save_result(folder,arm,fold,cohort,tr,va,model.predict(values[tr]),model.predict(values[va]))
  for arm in ['A0','A3','A4']:
   seed_everything(123);model=(ABMIL(in_dim=1024,dropout=.25) if arm=='A0' else PrototypeRisk(arm=='A4')).to(device)
   def forward(net,idx,dev):
    if arm=='A0':return torch.cat([net(bags[int(i)].to(dev))[0].reshape(-1) for i in idx])
    return net(h[idx].to(dev),p[idx].to(dev),mask[idx].to(dev))
   model,info=fit(model,forward,cohort,tr,dest/arm,device,epochs=1 if args.smoke else 30,stop=va,patience=10)
   save_result(dest/arm,arm,fold,cohort,tr,va,predict(model,forward,tr,device),predict(model,forward,va,device),info)
   del model;torch.cuda.empty_cache()
  dump(dest/'complete.json',dict(fold=fold,arms=5,prototype_fit_outer_train_only=True,selection='A neural uses outer validation C-index; not nested',smoke_only=args.smoke))
 dump(base/'complete.json',dict(folds=1 if args.smoke else 5,arms=5,wall_seconds=time.monotonic()-start,smoke_only=args.smoke))
if __name__=='__main__':main()
