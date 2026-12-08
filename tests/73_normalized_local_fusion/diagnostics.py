from protocol import *
import importlib.util,numpy as np,pandas as pd,torch,yaml
from torch.nn import functional as F
from sksurv.metrics import concordance_index_censored
from models import NormalizedLocalTeacher
from dataset import RadiomicsPaDataset,build_dataloader
spec=importlib.util.spec_from_file_location('trace70stats',ROOT/'tests/70_attention_layer_trace/trace_stats.py')
st=importlib.util.module_from_spec(spec);spec.loader.exec_module(st)

def main():
    assert torch.cuda.is_available();torch.set_num_threads(1);c,x,_=inputs();rows=[];ablations=[]
    for fold in range(5):
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));data=RadiomicsPaDataset(c,x,tr)
        for arm in ('A','B','C'):
            base=HERE;source=arm
            if arm in REFERENCES:
                folder,source=REFERENCES[arm];base=ROOT/'tests'/folder
            source_results=base/'results'/source/f'fold_{fold}'
            ck=base/'checkpoints'/source/f'fold_{fold}';mc=yaml.safe_load((ck/'model_config.yaml').read_text());mc['mode']=MODES[arm];mc['rank']=RANK
            model=NormalizedLocalTeacher(**mc).cuda().eval();model.load_state_dict(torch.load(ck/'best_model.pth',map_location='cuda',weights_only=True))
            for split,indices in [('train',tr),('val',va)]:
                collected=[];risk_full=[];risk_removed=[];events=[];times=[]
                with torch.no_grad():
                    for ct,pa,event,time,_ in build_dataloader(data,indices,batch_size=32,num_workers=0):
                        ct,pa=ct.cuda(),pa.cuda();q=model.pa_projection(model.pa_branch.compression(pa))
                        t=torch.stack([enc(ct[:,idx]) for enc,idx in zip(model.ct_encoders,model.feature_groups.values())],1)
                        w,b=model.coattn.in_proj_weight,model.coattn.in_proj_bias
                        qi=F.linear(q,w[:256],b[:256]);ki=F.linear(t,w[256:512],b[256:512])
                        logits=qi@ki.transpose(-2,-1)/16;a=logits.softmax(-1)
                        h=model.coattn(q,t,t,need_weights=False)[0]
                        base=model.token_fusion[0](torch.cat([q,h],dim=-1));delta=model.local_delta(q,h)
                        def predict(z):return model.risk_head(model.pool(z.relu())).squeeze(-1)
                        risk_full.extend(predict(base+delta).cpu().tolist());risk_removed.extend(predict(base).cpu().tolist())
                        events.extend(event.tolist());times.extend(time.tolist())
                        changed=((base+delta).argmax(1)!=base.argmax(1)).double().mean(-1)
                        stats={**{'logits_'+k:v for k,v in st.score_stats(logits).items()},**{'attention_'+k:v for k,v in st.attention_stats(a).items()},**{'H_'+k:v for k,v in st.token_stats(h).items()},
                          'delta_rms':delta.double().square().mean((1,2)).sqrt(),
                          'base_rms':base.double().square().mean((1,2)).sqrt(),
                          'delta_over_base_norm':delta.double().flatten(1).norm(dim=1)/base.double().flatten(1).norm(dim=1).clamp_min(1e-12),
                          'channel_argmax_changed_fraction':changed}
                        collected.append(pd.DataFrame({k:v.cpu().numpy() for k,v in stats.items()}))
                original=pd.read_csv(source_results/f'{split}_predictions.csv')
                np.testing.assert_allclose(risk_full,original.risk_score,atol=2e-6,rtol=2e-6)
                full_ci=concordance_index_censored(np.asarray(events,bool),np.asarray(times),np.asarray(risk_full))[0]
                removed_ci=concordance_index_censored(np.asarray(events,bool),np.asarray(times),np.asarray(risk_removed))[0]
                ablations.append(dict(arm=arm,fold=fold,split=split,full_cindex=full_ci,removed_cindex=removed_ci,
                    removal_delta=removed_ci-full_ci,risk_change_rms=float(np.sqrt(np.mean((np.asarray(risk_full)-risk_removed)**2)))))
                avg=pd.concat(collected).mean().to_dict();rows.append(dict(arm=arm,fold=fold,split=split,mode=MODES[arm],**avg))
            del model;torch.cuda.empty_cache()
    ab=pd.DataFrame(ablations);ab.to_csv(HERE/'branch_ablation_by_fold.csv',index=False)
    ab.groupby(['arm','split']).mean().drop(columns='fold').to_csv(HERE/'branch_ablation_summary.csv')
    df=pd.DataFrame(rows);df.to_csv(HERE/'attention_by_fold.csv',index=False)
    df.groupby(['arm','split']).mean(numeric_only=True).drop(columns='fold').to_csv(HERE/'attention_summary.csv')

if __name__=='__main__':main()
