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
    for arm in ('A','D','E','F'):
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
    assert len(df)==20 and np.isfinite(df[keys].to_numpy()).all()
    df.to_csv(HERE/'fold_metrics.csv',index=False)
    df.groupby('arm')[keys].agg(['mean','std']).to_csv(HERE/'summary.csv')
    sg=pd.DataFrame(subs);sg.to_csv(HERE/'subgroup_by_fold.csv',index=False)
    sg.groupby(['arm','split','group'])[['cindex','pairs']].mean().to_csv(HERE/'subgroup_summary.csv')
    dif=[]
    for fold in range(5):
        f=df[df.fold==fold].set_index('arm')
        for plus,minus in [('E','A'),('F','A'),('E','D'),('F','D')]:
            dif.append(dict(fold=fold,comparison=f'{plus}-{minus}',**{k:float(f.loc[plus,k]-f.loc[minus,k]) for k in keys}))
    pd.DataFrame(dif).to_csv(HERE/'paired_differences.csv',index=False)
    import subprocess
    subprocess.run([sys.executable,str(HERE/'diagnostics.py')],cwd=ROOT,check=True)
    means=df.groupby('arm')[keys].mean()
    lines=['# Test75：加强SurvRNC特征监督','',
        'A复用Test65最佳PAMT基线，D复用Test74 beta1；E/F仅把beta改为10/30，各五折共10次新GPU训练。模型参数量不变。',
        '固定原v8五折、EAGLE Top25 Virchow2、CT Radiomics413维、Token Concat+Max Pool、PAMT Top4 lambda0.1、原温度及优化设置。教师均从头联合训练，不加载项目单模态权重。',
        'SurvRNC作用于原256维患者池化特征，沿Cox风险批次累积后计算，保留上游梯度。损失温度2，不确定关系权重0.5，少于3个事件的批次按官方训练入口跳过辅助损失。','',
        '## 与官方源码的关系','',
        '已核对官方commit67429760c99bc707baf8b57f30fe125a56e11a5b。保留删失六类分类表，并用官方_func逐项核验。论文Eq1/2的分母应是anchor到候选的相似度，源码使用候选间子矩阵且排除了正样本。',
        '本实验明确按论文修改分母、纳入正样本、全观测时间差并列按>=处理、按论文对所有非自身正样本平均，并采用logsumexp稳定计算。因此这是修正后的单视图迁移，不是官方程序的完全复现。完整差异见SOURCE_REVIEW.md。',
        '官方ProgRnCLoss本身接收二维单视图特征，双视图在主训练入口的数据拼接中产生；本轮不做增强或复制患者。','',
        '| 组别 | beta | Train C | Val C | AUC36 | AUC60 |','|---|---:|---:|---:|---:|---:|']
    for arm,r in means.iterrows():lines.append('| '+arm+f' | {BETAS[arm]:g} | '+' | '.join(f'{r[k]:.4f}' for k in keys)+' |')
    lines+=['','## 验证集EE/EC','', '| 组别 | EE C | EC C |','|---|---:|---:|']
    for arm in ('A','D','E','F'):
        v=sg[(sg.arm==arm)&(sg.split=='val')].groupby('group').cindex.mean()
        lines.append(f'| {arm} | {v["EE"]:.4f} | {v["EC"]:.4f} |')
    rep=pd.read_csv(HERE/'representation_summary.csv');probe=pd.read_csv(HERE/'ridge_probe_summary.csv')
    lines+=['','## 冻结模型表征诊断','', '| 组别 | Train RNC | Val RNC | Val EE距离/时间差Spearman | Ridge Val C |','|---|---:|---:|---:|---:|']
    for arm in ('A','D','E','F'):
        r=rep[rep.arm==arm].set_index('split');pr=probe[(probe.arm==arm)&(probe.split=='val')].iloc[0]
        lines.append(f'| {arm} | {r.loc["train","rnc_eval_fixed_partition"]:.4f} | {r.loc["val","rnc_eval_fixed_partition"]:.4f} | {r.loc["val","event_distance_time_spearman"]:.4f} | {pr.cindex:.4f} |')
    grad=pd.read_csv(HERE/'gradient_summary.csv')
    lines+=['','## 实际特征梯度强度','', '| 组别 | Cox梯度 | 原始RNC梯度 | beta加权RNC梯度 | 加权RNC/Cox比 |','|---|---:|---:|---:|---:|']
    for _,r in grad.iterrows():
        lines.append(f'| {r.arm} | {r.cox_feature_gradient_norm:.6f} | {r.rnc_feature_gradient_norm:.6f} | {r.weighted_rnc_feature_gradient_norm:.6f} | {r.weighted_to_cox_ratio_of_means:.4%} |')
    lines+=['','梯度比先计算各训练折的梯度范数均值之比，再取五折均值；gradient_by_fold.csv另含每步比值的中位数，不能将二者混同。梯度仍在同一256维患者表征处测量，不是整个网络参数更新贡献，也未比较PAMT梯度。',
        'beta10/30的强度估算来自Test74 beta1，重训后以本轮实际测量为准；不假设其保持线性倍数。',
        '本轮只补充这两个beta，不自动扩大搜索。是否支持继续取决于表征诊断与验证预测共同结果，不能只看RNC训练损失降低。']
    lines+=['','Train/Val RNC均在eval模式、固定患者顺序、32人风险批次及同一合并尾批规则下计算，包含低事件批次的零损失。训练日志另外保留每epoch固定模型Train/Val RNC与Train eval C；额外评估保存/恢复训练随机状态。',
        '距离相关仅限事件患者，使用原256维特征欧氏距离与事件时间绝对差；患者对不独立，不将相关系数p值当独立统计证据。',
        '梯度范数在相同患者级256维特征张量上分别计算Cox、原始RNC和beta加权RNC，随后再对总目标统一backward。它不是参数梯度范数；无需新增头或detach训练特征。',
        '冻结特征Ridge：训练折内部事件分层3折选alpha=[1,10,100,1000,10000]；每次StandardScaler只拟合内部FIT，再在整个Outer Train重拟合，Outer Val不参与Ridge选alpha。',
        '但表征编码器已用整个Outer Train训练，并按Outer Val选择checkpoint。因此这只是条件于既有表征的读出诊断，不是整条表征学习流程的严格Nested CV，也不是独立测试。',
        'Ridge为低容量统计读出，按CPU sklearn拟合；10次新教师训练及checkpoint回放均强制GPU。',
        '单种子、既有Outer Val首个最佳epoch选模、基线经历史参数搜索、同队列反复探索，所有结果为探索性。不能仅凭更有序的特征空间宣称获得更多预后信息。',
        '没有引入新融合模块、乘性交互、数据增强或学生训练。原始特征、患者级预测及权重留本地。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,new_fits=10,reused_folds=10,device='cuda',
        official_censor_masks_verified=True,paper_denominator_verified=True,source_divergences_documented=True,
        gpu_preflight=True,reference_hashes_verified=True,selected_checkpoint_states_verified=True,
        frozen_feature_probe_complete=True))


if __name__=='__main__':main()
