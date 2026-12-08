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
    lines=['# Test76：病理子袋多视图风险一致性','',
        'A复用Test65最佳教师。B完整25-token与随机20-token视图分别接受Cox/PAMT，取均值。C在B基础上加入lambda1原始风险MSE，双侧均有梯度。B/C共10次新GPU训练。',
        '两组都保留CT不变，每次无放回移除5个病理token，不零填充，不复制结局或将两组视图拼成64人风险集。训练采样使用独立随机流，保留原token顺序。',
        '两组视图数、采样规则、每步更新预算、最大epoch及早停协议相同；实际早停epoch可以不同。原PAMT Top4、权重0.1、tau1、特征、v8五折、Adam及风险头均不变。',
        '所有新教师从头联合训练，不加载项目单模态权重。验证和选模只使用完整25-token视图。','',
        '| 组别 | Train C | Val C | AUC36 | AUC60 |','|---|---:|---:|---:|---:|']
    for arm,r in means.iterrows():lines.append('| '+arm+' | '+' | '.join(f'{r[k]:.4f}' for k in keys)+' |')
    lines+=['','## 验证集EE/EC','', '| 组别 | EE C | EC C |','|---|---:|---:|']
    for arm in ('A','B','C'):
        v=sg[(sg.arm==arm)&(sg.split=='val')].groupby('group').cindex.mean()
        lines.append(f'| {arm} | {v["EE"]:.4f} | {v["EC"]:.4f} |')
    stab=pd.read_csv(HERE/'stability_summary.csv')
    lines+=['','## 固定模型、关闭Dropout的十次子袋诊断','',
        '| 组别 | Val完整C | Val子袋平均C | 风险MSE/完整风险方差 | Spearman | 可比较患者对翻转比例 |',
        '|---|---:|---:|---:|---:|---:|']
    for _,r in stab[stab.split=='val'].iterrows():
        fields=['full_cindex','subbag_cindex_mean','variance_normalized_eval_mse','spearman_with_full_mean','comparable_pair_flip_fraction_mean']
        lines.append('| '+r['arm']+' | '+' | '.join(f'{r[k]:.6f}' for k in fields)+' |')
    ab=pd.read_csv(HERE/'modality_ablation_summary.csv');lines+=['','## 验证集模态置零干预','',
        '| 组别 | 完整模型C | CT置零C | 病理置零C |','|---|---:|---:|---:|']
    for arm in ('A','B','C'):
        v=ab[(ab.arm==arm)&(ab.split=='val')].set_index('mode')
        lines.append('| '+arm+' | '+' | '.join(f'{v.loc[k,"cindex"]:.6f}' for k in ('full','ct_zero','pa_zero'))+' |')
    lines+=['','本实验为简单单患者子袋一致性对照，不是InterMix的复现；没有混合不同患者、伪标签或长尾增广。参考论文仅提供稳定子袋的研究动机，文献：DOI10.1109/TMI.2025.3592359。',
        'lambda1和遮蔽20%是预先固定的首轮设置，不宣称为最优参数。训练时两视图均使用正常独立Dropout，因此训练MSE同时包含子袋和Dropout扰动。最终eval诊断关闭Dropout，用相同固定随机子袋跨模型对照。',
        '原始风险MSE受预测尺度影响，故同时给出按完整风险方差归一化的误差、排序相关和患者对翻转。降低MSE不能单独证明泛化提高。',
        '模态输入置零存在分布偏移，不作为精确的模态预后信息贡献或因果归因。',
        '主表均为五折平均；EE/EC在每折验证集中分别计算。单种子、Outer Val C-index首个最佳epoch选模、基线经历史筛选、同队列反复探索，结果仅作探索性。',
        '没有修改主流程、毕业论文、输入特征或训练划分，没有引入SurvRNC、乘性交互或项目单模态初始化。患者数据与权重留本地。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,new_fits=10,reused_folds=5,device='cuda',
        gpu_preflight=True,selected_checkpoint_states_verified=True,reference_hashes_verified=True,
        repeated_subbag_diagnostics=True,modality_ablation=True))


if __name__=='__main__':main()
