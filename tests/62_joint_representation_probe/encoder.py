"""Nested train-only learned features; never load a trained unimodal model."""
import importlib.util
import torch
from protocol import *
from dataset import cox_batch_sizes,RadiomicsPaDataset
from loss import cox_loss
from utils import seed_everything
from sksurv.metrics import concordance_index_censored

_spec=importlib.util.spec_from_file_location('matched62',ROOT/'tests/58_teacher_information_path/models.py')
_m=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_m)


def make(groups):return _m.MatchedTeacher(input_dim=413,variant='B',feature_groups=groups,dropout=.25,pa_model='abmil',pa_l2_normalize=False)


def predict_risk(model,data,ids):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(data.features[part].cuda(),torch.stack([data.path_features[k] for k in part]).cuda())[0].cpu().numpy()
                               for part in [ids[j:j+32] for j in range(0,len(ids),32)]])


def train(c,x,groups,ids,stop,out,epochs=30):
    out.mkdir(parents=True);seed_everything(123);data=RadiomicsPaDataset(c,x,ids);m=make(groups).cuda()
    opt=torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=5e-4);best=-np.inf;wait=0;state=None;history=[]
    for epoch in range(1,epochs+1):
        m.train();order=np.random.default_rng(123+epoch).permutation(ids);pos=0;losses=[]
        for size in cox_batch_sizes(len(ids),32):
            batch=order[pos:pos+size];pos+=size;opt.zero_grad()
            r=torch.cat([m(data.features[k].unsqueeze(0).cuda(),data.path_features[k].unsqueeze(0).cuda())[0] for k in batch])
            loss=cox_loss(r,torch.tensor(c.iloc[batch].time.to_numpy(),dtype=torch.float32,device='cuda'),torch.tensor(c.iloc[batch].event.to_numpy(),device='cuda'))
            if not torch.isfinite(loss):raise FloatingPointError('Encoder loss')
            loss.backward();opt.step();losses.append(float(loss.detach()))
        row=dict(epoch=epoch,train_batch_cox=float(np.mean(losses)))
        if stop is not None:
            r=predict_risk(m,data,stop);value=float(concordance_index_censored(c.iloc[stop].event.astype(bool),c.iloc[stop].time,r)[0]);row['stop_cindex']=value
            if value>best:best=value;selected=epoch;wait=0;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            else:wait+=1
        else:selected=epoch
        history.append(row)
        if stop is not None and wait>=10:break
    if state is not None:m.load_state_dict(state)
    pd.DataFrame(history).to_csv(out/'epochs.csv',index=False);torch.save(m.state_dict(),out/'model.pth')
    dump(out/'complete.json',dict(device='cuda',selected_epoch=selected,executed_epochs=len(history),fixed_budget=stop is None))
    return m,data,selected


def extract(m,data,indices):
    m.eval();pa=[];ct=[]
    with torch.no_grad():
        for start in range(0,len(indices),32):
            ids=indices[start:start+32];p=torch.stack([data.path_features[k] for k in ids]).cuda();x=data.features[ids].cuda()
            zp=m.pa_branch(p)[1]
            tokens=torch.stack([enc(x[:,ix]) for enc,ix in zip(m.ct_encoders,m.feature_groups.values())],1)
            zc=_m.value_readout(m.coattn,tokens).mean(1)
            pa.append(zp.cpu().numpy());ct.append(zc.cpu().numpy())
    return np.concatenate(pa),np.concatenate(ct)
