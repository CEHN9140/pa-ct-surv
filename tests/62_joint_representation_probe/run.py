"""One fold: fully nested encoder/penalty selection for four representation pairs."""
import argparse,itertools,traceback
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from sksurv.metrics import concordance_index_censored
from protocol import *
from encoder import train,extract
from dataset import RadiomicsPaDataset
from readout import fit,predict


def pair(arm,rawp,rawc,learnp,learnc):
    p,c=ARMS[arm]
    return (rawp if p=='raw' else learnp),(rawc if c=='raw' else learnc)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,choices=range(5),required=True);a=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);fold=a.fold;c,x,g=inputs();pool=np.flatnonzero(c.split.ne(fold));val=np.flatnonzero(c.split.eq(fold))
    root=HERE/'private'/f'fold_{fold}';root.mkdir(parents=True)
    data=RadiomicsPaDataset(c,x,pool)
    rawp=np.stack([bag.numpy().astype(np.float64).mean(0) for bag in data.path_features]);rawc=x.to_numpy(np.float64)
    np.savez_compressed(root/'raw.npz',pa=rawp,ct=rawc,case_ids=c.case_id.to_numpy(dtype=str))
    del data
    cv=[];proof=[];budgets=[]
    for inner,(fitlocal,heldlocal) in enumerate(StratifiedKFold(3,shuffle=True,random_state=123).split(pool,c.iloc[pool].event)):
        comp=pool[fitlocal];held=pool[heldlocal];fitids,stop=train_test_split(comp,test_size=.2,random_state=123,stratify=c.iloc[comp].event)
        proof.append(dict(inner=inner,train=comp.tolist(),held=held.tolist(),fit=fitids.tolist(),stop=stop.tolist()))
        out=HERE/'encoders'/f'fold_{fold}'/f'inner_{inner}'
        model,data,selected=train(c,x,g,fitids,stop,out/'select');budgets.append(selected);del model,data;torch.cuda.empty_cache()
        model,data,_=train(c,x,g,comp,None,out/'refit',selected)
        ids=np.r_[comp,held];learnp,learnc=extract(model,data,ids)
        np.savez_compressed(root/f'inner_{inner}.npz',ids=ids,pa=learnp,ct=learnc)
        del model,data;torch.cuda.empty_cache()
        print('ENCODER COMPLETE',fold,inner,'selected',selected,flush=True)
        for arm in ARMS:
            pmat,cmat=pair(arm,rawp[ids],rawc[ids],learnp,learnc);n=len(comp);initial=None
            for ap,ac in itertools.product(ALPHAS,repeat=2):
                row=dict(fold=fold,inner=inner,arm=arm,alpha_p=ap,alpha_c=ac)
                try:
                    model,info=fit(pmat[:n],cmat[:n],c.iloc[comp].time,c.iloc[comp].event,ap,ac,initial=initial)
                    initial=model['coef'];score=float(concordance_index_censored(c.iloc[held].event.astype(bool),c.iloc[held].time,predict(model,pmat[n:],cmat[n:]))[0])
                    row.update(cindex=score,**info)
                except (RuntimeError,FloatingPointError,ValueError) as exc:
                    initial=None;row.update(cindex=None,converged=False,error=str(exc))
                cv.append(row)
            pd.DataFrame(cv).to_csv(root/'inner_cv.csv',index=False)
            print('READOUT CV COMPLETE',fold,inner,arm,flush=True)
    dump(root/'splits.json',dict(outer_train=pool.tolist(),outer_val=val.tolist(),inner=proof))
    selected_epoch=int(np.median(budgets));model,data,_=train(c,x,g,pool,None,HERE/'encoders'/f'fold_{fold}'/'outer_refit',selected_epoch)
    ids=np.r_[pool,val];learnp,learnc=extract(model,data,ids);del model,data;torch.cuda.empty_cache()
    np.savez_compressed(root/'outer_features.npz',ids=ids,pa=learnp,ct=learnc)
    d=pd.DataFrame(cv);metrics=[]
    from metrics import scores
    for arm in ARMS:
        own=d[d.arm.eq(arm)];valid=own.groupby(['alpha_p','alpha_c']).filter(lambda rows:len(rows)==3 and rows.converged.all())
        means=valid.groupby(['alpha_p','alpha_c']).cindex.mean()
        if not len(means):raise RuntimeError('No complete penalty candidate')
        maximum=means.max();ties=[key for key,v in means.items() if np.isclose(v,maximum,rtol=0,atol=1e-12)]
        ap,ac=max(ties,key=lambda key:(key[0]*key[1],key[0],key[1]))
        pmat,cmat=pair(arm,rawp[ids],rawc[ids],learnp,learnc);n=len(pool)
        head,info=fit(pmat[:n],cmat[:n],c.iloc[pool].time,c.iloc[pool].event,ap,ac)
        dest=root/arm;dest.mkdir();np.savez_compressed(dest/'readout.npz',**head)
        risks=predict(head,pmat,cmat)
        for split,ix,r in [('train',pool,risks[:n]),('val',val,risks[n:])]:
            result=dict(fold=fold,arm=arm,split=split,alpha_p=ap,alpha_c=ac,encoder_epoch=selected_epoch,
                        pa_dim=pmat.shape[1],ct_dim=cmat.shape[1],**scores(r,c.iloc[ix],c.iloc[pool]))
            metrics.append(result)
            pd.DataFrame(dict(case_id=c.iloc[ix].case_id,time=c.iloc[ix].time,event=c.iloc[ix].event,risk=r)).to_csv(dest/f'{split}_predictions.csv',index=False)
        dump(dest/'solver.json',info)
        print('OUTER COMPLETE',fold,arm,metrics[-1]['cindex'],flush=True)
    pd.DataFrame(metrics).to_csv(HERE/f'fold_{fold}_metrics.csv',index=False)
    dump(HERE/'completed'/f'fold_{fold}.json',dict(complete=True,device='cuda',encoder_fits=7,inner_readout_fits=300,outer_readout_fits=4))


if __name__=='__main__':main()
