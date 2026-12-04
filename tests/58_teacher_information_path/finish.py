"""Audit paired predictions, frozen interventions and conditional bootstrap CIs."""
from sksurv.metrics import concordance_index_censored
from protocol import *
from inference import comparable,outcome,subgroup


def predictions(folder,fold,split,c):
    p=pd.read_csv(Path(folder)/f'fold_{fold}'/f'{split}_predictions.csv',dtype={'case_id':str})
    ref=c[c.split.eq(fold) if split=='val' else c.split.ne(fold)].set_index('case_id')
    assert p.case_id.is_unique and set(p.case_id)==set(ref.index)
    p=p.set_index('case_id').loc[ref.index]
    assert np.array_equal(p['dfs.status'],ref.event) and np.allclose(p['dfs.month'],ref.time)
    assert np.isfinite(p.risk_score).all()
    return p.risk_score.to_numpy(),ref


def main():
    from utils import save_cv_results
    from query_controls import run as query_controls
    query_controls()
    c,_,_=inputs();rows=[];fold_arrays=[];interventions=[];attention=[];changes=[]
    for variant in ['A','B']:
        data=[]
        for fold in range(5):
            folder=HERE/'results'/variant/f'fold_{fold}'
            assert (folder/'completed.json').exists()
            data.append(json.loads((folder/'metrics.json').read_text()))
        save_cv_results(data,HERE/'results'/variant)
    for fold in range(5):
        risks=[]
        for variant in ['A','B','C','D']:
            root=HERE/'results'/variant if variant in ['A','B'] else Path(SOURCES[variant]['results'])
            d=pd.read_csv(root/'metrics.csv');saved=d[d.fold.astype(str).eq(str(fold))].iloc[0]
            frame={'variant':variant,'fold':fold}
            for split in ['train','val']:
                r,ref=predictions(root,fold,split,c)
                cc=float(concordance_index_censored(ref.event.astype(bool),ref.time,r)[0])
                assert np.isclose(cc,saved[f'{split}_cindex'],atol=1e-7,rtol=0)
                frame[f'{split}_cindex']=cc
                if split=='val':risks.append(r);frame.update(subgroup(r,ref.time.to_numpy(),ref.event.to_numpy()))
            for key in ['auc_36m','auc_60m','train_loss','val_loss']:frame[key]=float(saved[key])
            frame['gap']=frame['train_cindex']-frame['val_cindex'];rows.append(frame)
        for variant in ['C','D']:
            p=HERE/'private/inference'/variant/f'fold_{fold}'/'predictions.npz'
            with np.load(p) as v:
                original=risks[2 if variant=='C' else 3]
                np.testing.assert_allclose(original,v['full'],atol=2e-4,rtol=2e-4)
                risks.append(v['uniform'].copy())
            attention.append(json.loads((HERE/'inference'/variant/f'fold_{fold}/attention_summary.json').read_text()))
        ref=c[c.split.eq(fold)]
        fold_arrays.append((np.stack(risks),ref.time.to_numpy(),ref.event.to_numpy()))
        interventions.extend(json.loads((HERE/'inference'/f'fold_{fold}_metrics.json').read_text()))
        changes.extend(json.loads((HERE/'inference'/f'fold_{fold}_pair_changes.json').read_text()))
    table=pd.DataFrame(rows);table.to_csv(HERE/'fold_metrics.csv',index=False)
    keys=['train_cindex','val_cindex','auc_36m','auc_60m','val_EE_cindex','val_EC_cindex','gap']
    summary=table.groupby('variant')[keys].agg(['mean','std']);summary.columns=['_'.join(k) for k in summary.columns]
    summary.to_csv(HERE/'summary.csv')
    inf=pd.DataFrame(interventions);inf.to_csv(HERE/'uniform_inference_by_fold.csv',index=False)
    ag=inf.groupby(['variant','mode'])[['val_cindex','auc_36m','auc_60m','val_EE_cindex','val_EC_cindex']].mean()
    ag.to_csv(HERE/'uniform_inference_summary.csv')
    att=pd.DataFrame(attention);att.to_csv(HERE/'attention_by_fold.csv',index=False)
    att.groupby('variant').mean(numeric_only=True).drop(columns='fold').to_csv(HERE/'attention_summary.csv')
    pd.DataFrame(changes).to_csv(HERE/'uniform_pair_changes.csv',index=False)
    contrasts=[('B-A',0,1),('C-B',1,2),('D-C',2,3),('C_uniform-C_full',2,4),('D_uniform-D_full',3,5)]
    bootstrap=1000;rng=np.random.default_rng(20261205);samples={}
    point={}
    for risks,t,e in fold_arrays:
        i,j=comparable(t,e);codes=np.stack([outcome(r,i,j) for r in risks]);credit=(codes+1)/2.
        counts=rng.multinomial(len(t),np.full(len(t),1/len(t)),size=bootstrap)
        for label,mask in [('Overall',np.ones(len(i),bool)),('EE',e[j]>0),('EC',e[j]==0)]:
            weights=(counts[:,i[mask]]*counts[:,j[mask]]).astype(float);den=weights.sum(1)
            assert (den>0).all()
            for name,old,new in contrasts:
                delta=credit[new,mask]-credit[old,mask];key=(name,label)
                samples.setdefault(key,[]).append((weights@delta)/den)
                point.setdefault(key,[]).append(float(delta.mean()))
    pairs=[]
    for (name,label),values in samples.items():
        v=np.stack(values).mean(0)
        pairs.append(dict(contrast=name,stratum=label,delta_cindex=float(np.mean(point[(name,label)])),
            ci95_lower=float(np.quantile(v,.025)),ci95_upper=float(np.quantile(v,.975)),bootstrap=bootstrap,
            unit='patients resampled within each outer fold; same fixed predictions'))
    pair_table=pd.DataFrame(pairs);pair_table.to_csv(HERE/'paired_differences.csv',index=False)
    text='# 教师CT信息路径匹配对照\n\n所有新增训练在GPU；A/B新初始化，C/D为严格匹配的既有GPU模型，没有单模态权重初始化。\n\n'
    text+=summary.to_markdown(floatfmt='.5f')+'\n\n相邻结构差异与冻结均匀干预\n\n'+pair_table.to_markdown(index=False,floatfmt='.5f')
    text+='\n\n注意力诊断（各fold均值）\n\n'+pd.read_csv(HERE/'attention_summary.csv').to_markdown(index=False,floatfmt='.6f')
    text+='\n\n均匀干预验证结果\n\n'+ag.to_markdown(floatfmt='.5f')
    text+='\n\nQuery替换冻结检查\n\n'+pd.read_csv(HERE/'query_controls_summary.csv').to_markdown(index=False,floatfmt='.5f')
    text+='\n患者内平均Query保留该患者全局病理表示但移除Patch间Query差异；固定训练集平均Query仅在Outer Train计算，并只替换MHA的Q，独立病理分支与患者自身CT的K/V均保持不变。Query平均也会改变模长和分布，因此仍是诊断性扰动，不能把效果完全归因于病理身份。\n'
    text+='\n\nA/B保留共同V和输出仿射映射，融合头及PA初始化严格相同。C还包含Q/K、Query投影、learned Pool及Attention Dropout，因此C−B包含这些机制的整体变化，不是单个注意力权重的纯因果效应。冻结均匀干预保留同一模型权重，只替换CT读出；其分布变化同样限制解释。\n'
    text+='\n名义bootstrap区间条件于已训练模型，未覆盖重训、外层选轮、既往探索及多重比较；各模型都按Outer Val C-index选轮，不是Nested CV。结果只能支持或削弱特定机制假设，不能仅凭未观察到差异排除互补信息，也不能宣称发现根因。\n'
    (HERE/'report.md').write_text(text)
    dump(HERE/'verification.json',dict(complete=True,new_training_fits=10,reused_gpu_model_folds=10,
        patients=721,events=251,folds=5,original_frozen_predictions_replayed=True,
        effective_ct_pool_reconstruction_checked=True,train_val_predictions_recomputed=True,
        conditional_bootstrap_replicates=bootstrap,no_unimodal_weight_initialization=True))


if __name__=='__main__':main()
