from protocol import *
import numpy as np,pandas as pd


def subgroup(path):
    f=pd.read_csv(path);t=f['dfs.month'].to_numpy(dtype=np.float32)
    e=f['dfs.status'].to_numpy().astype(bool);r=f.risk_score.to_numpy()
    mask=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(~e)[None,:]))
    i,j=np.where(mask);d=r[i]-r[j];s=np.where(d>1e-8,1.,np.where(d < -1e-8,0.,.5))
    return [dict(group=g,pairs=int(use.sum()),cindex=float(s[use].mean()))
            for g,use in [('overall',np.ones(len(i),dtype=bool)),('EE',e[j]),('EC',~e[j])]]


def main():
    rows=[];subs=[];refs=json.loads((HERE/'references.json').read_text())
    assert json.loads((HERE/'gpu_preflight.json').read_text())['passed']
    for arm in ('A','B','C'):
        base=HERE;source_arm=arm
        if arm in REFERENCES:
            folder,source_arm=REFERENCES[arm];base=ROOT/'tests'/folder
        for fold in range(5):
            p=base/'results'/source_arm/f'fold_{fold}';done=json.loads((p/'completed.json').read_text())
            assert done['complete'] and done['device']=='cuda' and done['checkpoint_matches_selected_model']
            if arm in refs:
                cp=base/'checkpoints'/source_arm/f'fold_{fold}'/'best_model.pth'
                assert hashlib.sha256(cp.read_bytes()).hexdigest()==refs[arm]['checkpoints'][str(fold)]
                assert hashlib.sha256((p/'metrics.json').read_bytes()).hexdigest()==refs[arm]['metrics'][str(fold)]
            rows.append(dict(json.loads((p/'metrics.json').read_text()),arm=arm))
            for split in ('train','val'):
                subs.extend(dict(arm=arm,fold=fold,split=split,**s) for s in subgroup(p/f'{split}_predictions.csv'))
    df=pd.DataFrame(rows);keys=['train_cindex','val_cindex','auc_36m','auc_60m']
    assert len(df)==15 and np.isfinite(df[keys].to_numpy()).all()
    df.to_csv(HERE/'fold_metrics.csv',index=False)
    df.groupby('arm')[keys].agg(['mean','std']).to_csv(HERE/'summary.csv')
    sg=pd.DataFrame(subs);sg.to_csv(HERE/'subgroup_by_fold.csv',index=False)
    sg.groupby(['arm','split','group'])[['cindex','pairs']].mean().to_csv(HERE/'subgroup_summary.csv')
    dif=[]
    for fold in range(5):
        f=df[df.fold==fold].set_index('arm')
        for plus,minus in [('B','A'),('C','A'),('C','B')]:
            dif.append(dict(fold=fold,comparison=f'{plus}-{minus}',**{k:float(f.loc[plus,k]-f.loc[minus,k]) for k in keys}))
    pd.DataFrame(dif).to_csv(HERE/'paired_differences.csv',index=False)
    import subprocess
    subprocess.run([sys.executable,str(HERE/'diagnostics.py')],cwd=ROOT,check=True)
    means=df.groupby('arm')[keys].mean()
    lines=['# Test73：局部低秩条件交互与同参数量非交互对照','',
        'A：复用Test65最佳PAMT基线。B：新增WO[LN(UP Q) + LN(UC H)]。C：新增WO[LN(UP Q) ⊙ LN(UC H)]。秩固定16，三线性层无bias，B/C各新增12288参数。',
        '保留原有加法融合路径，新增项在原ReLU及Dropout之前加入。仅新增低秩分支使用无仿射LayerNorm16 eps1e-5，WO按Normal(0,0.001²)非零初始化，UP/UC使用相同Xavier初始权重。共享原模块及随机状态一致；首个预测反传时UP、UC、WO均有梯度，预检通过。',
        'B分别变换两种模态后相加，C逐元素相乘；B的LayerNorm为非线性，不能再当作Test72的可吸收线性映射。两组控制参数量和分支位置，不保证相同函数表达能力。',
        'tau=1，PAMT Top4 lambda0.1，不改特征、v8划分、优化器、学习率、dropout或风险头。B/C共10次新GPU从头联合训练，不加载项目单模态权重。','',
        '| 组别 | Train C | Val C | AUC36 | AUC60 |','|---|---:|---:|---:|---:|']
    for arm,r in means.iterrows():lines.append('| '+arm+' | '+' | '.join(f'{r[k]:.4f}' for k in keys)+' |')
    lines+=['','## 验证集EE/EC','', '| 组别 | EE C | EC C |','|---|---:|---:|']
    for arm in ('A','B','C'):
        v=sg[(sg.arm==arm)&(sg.split=='val')].groupby('group').cindex.mean()
        lines.append(f'| {arm} | {v["EE"]:.4f} | {v["EC"]:.4f} |')
    att=pd.read_csv(HERE/'attention_summary.csv');lines+=['','## 新增分支对局部选择的作用','',
        '| 组别 | 新增项RMS | 原融合RMS | 新增/原范数比 | ReLU前通道argmax改变比例 |',
        '|---|---:|---:|---:|---:|']
    for _,r in att[att.split=='val'].iterrows():
        fields=['delta_rms','base_rms','delta_over_base_norm','channel_argmax_changed_fraction']
        lines.append('| '+r['arm']+' | '+' | '.join(f'{r[k]:.6f}' for k in fields)+' |')
    ab=pd.read_csv(HERE/'branch_ablation_summary.csv');lines+=['','## 移除新增分支的固定模型验证干预','',
        '| 组别 | 完整Val C | 移除后Val C | ΔC（移除−完整） | 风险变化RMS |','|---|---:|---:|---:|---:|']
    for _,r in ab[ab.split=='val'].iterrows():
        fields=['full_cindex','removed_cindex','removal_delta','risk_change_rms']
        lines.append('| '+r['arm']+' | '+' | '.join(f'{r[k]:.6f}' for k in fields)+' |')
    gradrows=[]
    for arm in ARMS:
        for fold in range(5):
            gr=pd.read_csv(HERE/'results'/arm/f'fold_{fold}'/'gradient_steps.csv')
            assert len(gr)>0
            for layer in ('up.weight','uc.weight','wo.weight'):
                v=gr[layer+'_grad_norm'];assert np.isfinite(v).all()
                gradrows.append(dict(arm=arm,fold=fold,layer=layer,updates=len(gr),first_gradient=float(v.iloc[0]),
                    mean_gradient=float(v.mean()),median_gradient=float(v.median()),max_gradient=float(v.max()),zero_fraction=float((v==0).mean())))
    gr=pd.DataFrame(gradrows);gr.to_csv(HERE/'gradient_by_fold.csv',index=False)
    gr.groupby(['arm','layer']).mean(numeric_only=True).drop(columns='fold').to_csv(HERE/'gradient_summary.csv')
    lines+=['','梯度记录为每次Adam更新前的实际总损失梯度范数（尚未加入Adam weight decay），不是梯度因果贡献。gradient_by_fold.csv包含首步、均值、中位数、最大值和零梯度比例；各训练折/组可能具有不同的早停更新数。',
        '移除新增项是同一选中checkpoint下的推理干预，可能带来分布偏移；C-index变化不能当作分支独立训练性能或生物因果贡献。响应小不一定预测作用小。',
        '通道argmax明确在ReLU前计算，避免全负通道经ReLU后的并列选择被误读。',
        '本轮同时改变分支归一化和WO初始化，不能分别识别两项修改的独立作用。只有B/C在本轮内构成匹配的相加/相乘对照。',
        '单种子、Outer Val C-index首个最佳epoch选模，非Nested CV；基线此前经多配置筛选且队列反复使用，结果为探索性证据。',
        '所有主表先患者内统计、折内平均再五折平均，EE/EC为折内可比较对描述。原特征、PAMT、温度、主流程及毕业论文结果保持原配置。权重和患者级预测留本地。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,new_fits=10,reused_folds=5,device='cuda',
         gpu_preflight=True,selected_checkpoint_states_verified=True,reference_hashes_verified=True,
         branch_ablation_completed=True,gradient_logging_completed=True))


if __name__=='__main__':main()
