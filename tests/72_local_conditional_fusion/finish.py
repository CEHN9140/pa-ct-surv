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
    lines=['# Test72：局部低秩条件交互与同参数量非交互对照','',
        'A：复用Test65最佳PAMT基线。B：新增WO(UP Q + UC H)。C：新增WO[(UP Q) ⊙ (UC H)]。秩固定16，三线性层无bias，B/C各新增12288参数。',
        '保留原有加法融合路径，新增项在原ReLU及Dropout之前加入。WO零初始化，UP/UC使用相同Xavier初始权重，三组共享模块初始值和随机状态一致。首步只有WO得到非零梯度，之后梯度进入UP/UC；预检验证两步梯度。',
        'B是独立模态映射的线性相加，可并入原融合线性层；它控制参数数量及重参数化，不意味着与C具有相同函数表达能力。',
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
    lines+=['','上述argmax变化是在同一最终checkpoint下移除新增分支的数值干预；不等同于病理重要性或生物因果贡献。通道全为负值时ReLU后可能并列，故此指标明确在ReLU前计算。',
        '表格先患者内统计，再折内平均，最后五折平均；EE/EC为各折可比较患者对的描述性指标。',
        '单种子、Outer Val C-index首个最佳epoch选模，非Nested CV；基线此前通过多组参数搜索筛选，既有队列反复探索。因此只能作为探索性方法比较。',
        '没有新增温度搜索、归一化、对齐损失或学生训练。权重、训练曲线图和患者级预测仅在本地保存。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,new_fits=10,reused_folds=5,device='cuda',
         gpu_preflight=True,selected_checkpoint_states_verified=True,reference_hashes_verified=True,local_fusion_diagnostics_completed=True))



if __name__=='__main__':main()
