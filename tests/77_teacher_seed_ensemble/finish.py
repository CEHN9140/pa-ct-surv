from protocol import *
import pandas as pd
from analysis import calibrate,pair_analysis
from visualization.survival_plots import read_predictions,fold_metrics
KEYS=['train_cindex','val_cindex','val_EE_cindex','val_EC_cindex','auc_36m','auc_60m']

def main():
    records=[];pairrows=[];counts=[];corrections=[];subgroups=[];normalization=[];selections=[]
    names=[f'seed_{s}' for s in SEEDS]
    for fold in range(5):
        frames={};metrics={}
        for seed,name in zip(SEEDS,names):
            res=HERE/'results'/name/f'fold_{fold}';done=json.loads((res/'completed.json').read_text())
            assert done['complete'] and done['fits']==2 and done['outer_val_not_used_for_selection']
            selections.append(dict(seed=seed,fold=fold,selected_epoch=done['selected_epoch'],roles_sha256=done['roles']['roles_sha256']))
            frames[name]={split:read_predictions(res/'outer'/f'{split}_predictions.csv') for split in ('train','val')}
            for split in ('train','val'):frames[name][split]['dfs.month']=frames[name][split]['dfs.month'].astype(np.float32)
            metrics[name]=json.loads((res/'outer/metrics.json').read_text())
            if seed!=SEEDS[0]:
                for split in ('train','val'):
                    a,b=frames[names[0]][split],frames[name][split]
                    assert a.case_id.tolist()==b.case_id.tolist()
                    np.testing.assert_array_equal(a[['dfs.month','dfs.status']],b[['dfs.month','dfs.status']])
        tr=np.stack([frames[name]['train'].risk_score.to_numpy() for name in names]);va=np.stack([frames[name]['val'].risk_score.to_numpy() for name in names])
        et,ev,mu,sd=calibrate(tr,va)
        ensemble={split:frames[names[0]][split].copy() for split in ('train','val')}
        ensemble['train']['risk_score']=et;ensemble['val']['risk_score']=ev
        private=HERE/'ensemble_private'/f'fold_{fold}';private.mkdir(parents=True,exist_ok=False)
        for split in ('train','val'):ensemble[split].to_csv(private/f'{split}_predictions.csv',index=False)
        _,em=fold_metrics(ensemble['train'],ensemble['val'],(36.,60.))
        for k in ('train_cindex','val_cindex','auc_36m','auc_60m'):assert np.isfinite(em[k])
        dump(private/'metrics.json',{k:em[k] for k in ('train_cindex','val_cindex','auc_36m','auc_60m')})
        for seed,m,s in zip(SEEDS,mu,sd):normalization.append(dict(seed=seed,fold=fold,train_risk_mean=float(m),train_risk_population_std=float(s),scope='outer_train_eval_only',weight=1/3))
        local_sub=[]
        for split,risks,ens in [('train',tr,et),('val',va,ev)]:
            ref=frames[names[0]][split]
            pp,cc,co,ss=pair_analysis(ref['dfs.month'],ref['dfs.status'],risks,ens,names)
            pairrows.extend(dict(fold=fold,split=split,**r) for r in pp)
            counts.extend(dict(fold=fold,split=split,**r) for r in cc)
            corrections.extend(dict(fold=fold,split=split,**r) for r in co)
            local_sub.extend(dict(fold=fold,split=split,**r) for r in ss)
        subgroups.extend(local_sub)
        for name in names+['ensemble']:
            m=em if name=='ensemble' else metrics[name]
            row={k:float(m[k]) for k in ('train_cindex','val_cindex','auc_36m','auc_60m')}
            for group in ('EE','EC'):
                row[f'val_{group}_cindex']=next(r['cindex'] for r in local_sub if r['model']==name and r['split']=='val' and r['group']==group)
            records.append(dict(model=name,fold=fold,**row))
    df=pd.DataFrame(records);df.to_csv(HERE/'fold_metrics.csv',index=False)
    df.groupby('model')[KEYS].agg(['mean','std']).to_csv(HERE/'per_model_summary.csv')
    members=df[df.model!='ensemble'];means=members.groupby('fold')[KEYS].mean();ens=df[df.model=='ensemble'].set_index('fold')[KEYS]
    differences=(ens-means);differences.to_csv(HERE/'ensemble_minus_mean_by_fold.csv')
    table=df.groupby('model')[KEYS].mean().reindex(names+['ensemble'])
    table.loc['single_model_average']=means.mean();table.loc['ensemble_minus_average']=differences.mean()
    table=table.reindex(names+['single_model_average','ensemble','ensemble_minus_average']);table.to_csv(HERE/'summary.csv')
    seedmeans=members.groupby('model')[KEYS].mean()
    seedmeans.agg(['mean','std']).to_csv(HERE/'seed_mean_variability.csv')
    members.groupby('fold')[KEYS].agg(['mean','std']).to_csv(HERE/'seed_variability_by_fold.csv')
    pd.DataFrame(normalization).to_csv(HERE/'ensemble_calibration.csv',index=False)
    pd.DataFrame(selections).to_csv(HERE/'inner_selections.csv',index=False)
    outputs=[('prediction_pair_similarity',pairrows,['split','model_a','model_b','group']),
             ('pair_correct_counts',counts,['split','group','category']),
             ('ensemble_corrections',corrections,['split','member','group']),
             ('subgroup',subgroups,['split','model','group'])]
    for name,rows,groups in outputs:
        frame=pd.DataFrame(rows);frame.to_csv(HERE/f'{name}_by_fold.csv',index=False)
        frame.groupby(groups).mean(numeric_only=True).drop(columns='fold').to_csv(HERE/f'{name}_summary.csv')
    lines=['# Test77：教师独立种子预测差异、共同错误与固定集成','',
        '固定Test65结构及Cox+0.1PAMT Top4；Seed123/42/7，原v8五折。每成员/折内层FIT/STOP选轮，再在完整Outer Train全新初始化重训；共15次内层＋15次外层训练。',
        '所有种子共享同一折内事件分层80/20划分，划分种子固定123，不随训练种子变化。内层最多30epoch、patience10，STOP首个最佳C-index选轮；外层只训练选定轮数，无Outer Val loader参与训练过程。',
        '每个种子都重新训练，未复用按Outer Val选轮的历史Seed123权重。内层scaler只拟合FIT，外层scaler只拟合Outer Train；外层模型不加载内层或项目单模态权重。',
        '集成固定三成员、等权；每折各模型的风险均值与总体标准差(ddof0)只使用该成员Outer Train eval风险。先各自标准化，再对每个患者平均；不根据Outer Val挑成员、权重或轮次。','',
        '| 模型 | Train C | Val C | Val EE | Val EC | AUC36 | AUC60 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,r in table.iterrows():lines.append('| '+name+' | '+' | '.join(f'{r[k]:.4f}' for k in KEYS)+' |')
    var=seedmeans.val_cindex
    lines+=['',f'三个种子的五折平均Val C：均值{var.mean():.6f}，种子间样本标准差{var.std(ddof=1):.6f}。per_model_summary.csv的std是折间标准差，两者不能混同；seed_variability_by_fold.csv另报告每折内的种子波动。',
        '', '## 验证集预测差异','', '| 模型对 | 风险Spearman | Overall错误Jaccard | Overall排序分歧比例 |','|---|---:|---:|---:|']
    ps=pd.DataFrame(pairrows);ps=ps[(ps.split=='val')&(ps.group=='overall')].groupby(['model_a','model_b']).mean(numeric_only=True)
    for (a,b),r in ps.iterrows():lines.append(f'| {a}/{b} | {r.risk_spearman:.6f} | {r.wrong_jaccard:.6f} | {r.ordering_disagreement_fraction:.6f} |')
    lines+=['','## 可比较患者对的正确模型个数','', '| 类型 | 0个正确 | 1个正确 | 2个正确 | 3个正确 | 含风险并列比例 |','|---|---:|---:|---:|---:|---:|']
    pc=pd.DataFrame(counts);pc=pc[pc.split=='val'].groupby(['group','category']).fraction.mean()
    for group in ('overall','EE','EC'):
        vals=[pc.loc[(group,f'{i}_correct')] for i in range(4)]+[pc.loc[(group,'any_risk_tie')]]
        lines.append('| '+group+' | '+' | '.join(f'{v:.2%}' for v in vals)+' |')
    lines+=['','0/1/2/3正确的比例以该折不含任何成员风险并列的患者对为分母；并列单列，不强行当错。正式C-index仍给风险并列0.5分。错误Jaccard使用严格反向排序的错误集合；排序分歧包含一方并列情况。风险Spearman计算该折全部患者，不是局限于EE/EC子群。',
        '全部统计只在同一折内比较，不跨折拼接风险后计算患者对。主表取五折平均；患者对和重复出现的训练患者并非独立样本。',
        'ensemble_corrections_by_fold.csv逐成员、逐Overall/EE/EC记录wrong→correct、correct→wrong、含并列的credit gain/loss及净分值；不能将对三个成员的纠错数量相加当作独立患者对。',
        'pair_majority_correct_descriptive只是描述，可能不对应无环排序或有效患者级风险函数，未用于集成预测。',
        '结果区分训练随机性相关差异和共同观测错误，不能严格分解统计偏差、方差、不可约噪声，也不能据共同错误认定影像没有更多信息。只有3个训练种子，不能据此精确估计完整训练分布。',
        '虽然本轮Outer Val不选模，但队列与Test65结构/参数已被历史实验反复探索，仍是探索性内部验证。内层使用单次STOP留出，不是多折内层CV；历史Outer Val最佳数值不可与本轮直接归因比较。',
        '未修改输入特征、原始五折、模型模块或损失；CT原有全队列X-only预过滤413维的限制保留。无项目单模态初始化。患者级预测及权重仅本地保存。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,new_fits=30,members=3,outer_folds=5,inner_shared_roles=True,
        selection='inner STOP only',outer_refit_fixed_epochs=True,ensemble_train_only_standardization=True,
        members_and_weights_prespecified=True,analysis_within_fold_only=True))
if __name__=='__main__':main()
