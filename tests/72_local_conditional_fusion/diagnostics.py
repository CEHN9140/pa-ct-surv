from protocol import *
import importlib.util,numpy as np,pandas as pd,torch,yaml
from torch.nn import functional as F
from models import LocalConditionalTeacher
from dataset import RadiomicsPaDataset,build_dataloader
spec=importlib.util.spec_from_file_location('trace70stats',ROOT/'tests/70_attention_layer_trace/trace_stats.py')
st=importlib.util.module_from_spec(spec);spec.loader.exec_module(st)

def main():
    assert torch.cuda.is_available();torch.set_num_threads(1);c,x,_=inputs();rows=[]
    for fold in range(5):
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));data=RadiomicsPaDataset(c,x,tr)
        for arm in ('A','B','C'):
            base=HERE;source=arm
            if arm in REFERENCES:
                folder,source=REFERENCES[arm];base=ROOT/'tests'/folder
            ck=base/'checkpoints'/source/f'fold_{fold}';mc=yaml.safe_load((ck/'model_config.yaml').read_text());mc['mode']=MODES[arm];mc['rank']=RANK
            model=LocalConditionalTeacher(**mc).cuda().eval();model.load_state_dict(torch.load(ck/'best_model.pth',map_location='cuda',weights_only=True))
            for split,indices in [('train',tr),('val',va)]:
                collected=[]
                with torch.no_grad():
                    for ct,pa,_,_,_ in build_dataloader(data,indices,batch_size=32,num_workers=0):
                        ct,pa=ct.cuda(),pa.cuda();q=model.pa_projection(model.pa_branch.compression(pa))
                        t=torch.stack([enc(ct[:,idx]) for enc,idx in zip(model.ct_encoders,model.feature_groups.values())],1)
                        w,b=model.coattn.in_proj_weight,model.coattn.in_proj_bias
                        qi=F.linear(q,w[:256],b[:256]);ki=F.linear(t,w[256:512],b[256:512])
                        logits=qi@ki.transpose(-2,-1)/16;a=logits.softmax(-1)
                        h=model.coattn(q,t,t,need_weights=False)[0]
                        base=model.token_fusion[0](torch.cat([q,h],dim=-1));delta=model.local_delta(q,h)
                        changed=((base+delta).argmax(1)!=base.argmax(1)).double().mean(-1)
                        stats={**{'logits_'+k:v for k,v in st.score_stats(logits).items()},**{'attention_'+k:v for k,v in st.attention_stats(a).items()},**{'H_'+k:v for k,v in st.token_stats(h).items()},
                          'delta_rms':delta.double().square().mean((1,2)).sqrt(),
                          'base_rms':base.double().square().mean((1,2)).sqrt(),
                          'delta_over_base_norm':delta.double().flatten(1).norm(dim=1)/base.double().flatten(1).norm(dim=1).clamp_min(1e-12),
                          'channel_argmax_changed_fraction':changed}
                        collected.append(pd.DataFrame({k:v.cpu().numpy() for k,v in stats.items()}))
                avg=pd.concat(collected).mean().to_dict();rows.append(dict(arm=arm,fold=fold,split=split,mode=MODES[arm],**avg))
            del model;torch.cuda.empty_cache()
    df=pd.DataFrame(rows);df.to_csv(HERE/'attention_by_fold.csv',index=False)
    df.groupby(['arm','split']).mean(numeric_only=True).drop(columns='fold').to_csv(HERE/'attention_summary.csv')

if __name__=='__main__':main()
