from protocol import *
import torch
from network import Student
from dataset import RadiomicsDataset
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc
from sksurv.util import Surv


def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU checkpoint replay required')
    torch.set_num_threads(1);c,x=inputs();rows=[];curves=[];reproduction=[];checked=0
    for fold in range(5):
        target=np.load(HERE/'private/teacher'/f'fold_{fold}.npz')
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold))
        assert np.array_equal(target['case_ids'],c.case_id.to_numpy(dtype=str))
        for key in ['risk','features','logp']:
            assert np.isfinite(target[key][tr]).all() and np.isnan(target[key][va]).all()
        np.testing.assert_allclose(np.exp(target['logp'][tr]).sum(1),1.,atol=1e-10)
        proof=json.loads((HERE/'private/teacher'/f'fold_{fold}_audit.json').read_text())
        assert proof['checkpoint_sha256']==sha(TEACHER/'模型与配置'/f'fold_{fold}/best_model.pth')
    for method in METHODS:
        assert (HERE/'completed'/f'{method}.json').exists()
        for fold in range(5):
            tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));data=RadiomicsDataset(c,x,tr)
            out=HERE/'results'/method/f'fold_{fold}';stored=json.loads((out/'metrics.json').read_text())
            history=pd.read_csv(out/'epochs.csv');assert int(history.iloc[history.val_cindex.argmax()].epoch)==stored['selected_epoch']
            curves.append(history.assign(method=method,fold=fold))
            model=Student(method).cuda().eval().requires_grad_(False)
            model.load_state_dict(torch.load(HERE/'checkpoints'/method/f'fold_{fold}/best_model.pth',map_location='cuda',weights_only=True))
            train_y=Surv.from_arrays(c.iloc[tr].event.astype(bool),c.iloc[tr].time)
            for split,ix in [('train',tr),('val',va)]:
                p=pd.read_csv(out/f'{split}_predictions.csv',dtype={'case_id':str}).set_index('case_id');ref=c.iloc[ix]
                assert p.index.is_unique and set(p.index)==set(ref.case_id);p=p.loc[ref.case_id]
                assert np.array_equal(p['dfs.status'],ref.event);np.testing.assert_allclose(p['dfs.month'],ref.time)
                replay=[]
                with torch.no_grad():
                    for start in range(0,len(ix),32):replay.extend(model(data.features[ix[start:start+32]].cuda()).cpu().numpy())
                np.testing.assert_allclose(replay,p.risk_score,atol=2e-5,rtol=2e-5);checked+=1
                score=float(concordance_index_censored(ref.event.astype(bool),ref.time,p.risk_score)[0]);assert abs(score-stored[f'{split}_cindex'])<1e-7
                if split=='val':
                    y=Surv.from_arrays(ref.event.astype(bool),ref.time)
                    for month in [36,60]:assert abs(float(cumulative_dynamic_auc(train_y,y,p.risk_score,[month])[0][0])-stored[f'auc_{month}m'])<1e-7
                    if method in ['no_kd','listwise_kl']:
                        source=ROOT/('毕业论文/02_单模态CT/结果' if method=='no_kd' else '毕业论文/04_CT学生_KL/结果')/f'fold_{fold}/val_predictions.csv'
                        old=pd.read_csv(source,dtype={'case_id':str}).set_index('case_id').loc[ref.case_id]
                        reproduction.append(dict(method=method,fold=fold,max_risk_abs_difference=float(np.max(np.abs(old.risk_score-p.risk_score))),
                            previous_cindex=float(concordance_index_censored(ref.event.astype(bool),ref.time,old.risk_score)[0]),current_cindex=score))
            rows.append(stored);del model;torch.cuda.empty_cache()
    table=pd.DataFrame(rows);table.to_csv(HERE/'fold_metrics.csv',index=False)
    keys=['train_cindex','val_cindex','auc_36m','auc_60m','train_loss','val_loss']
    summary=table.groupby('method')[keys].agg(['mean','std']);summary.columns=['_'.join(k) for k in summary.columns];summary=summary.reindex(METHODS)
    summary.to_csv(HERE/'summary.csv');pd.concat(curves).to_csv(HERE/'training_curves.csv',index=False)
    pd.DataFrame(reproduction).to_csv(HERE/'baseline_reproduction.csv',index=False)
    text='# 毕业论文知识蒸馏六组对比\n\n'+summary.to_markdown(floatfmt='.6f')
    text+='\n\n同一归档GPU教师（PAMT Top2、权重10），同一新初始化Radiomics DeepSurv学生。全部30次训练在GPU；除无KD外权重固定10，Listwise T8，概率KL使用24/60月三段概率无额外温度。FitNet与RKD为明确的任务适配，详见README。\n'
    text+='\n各损失量纲不同，统一权重是本轮固定条件，并不代表同等梯度强度或各方法最佳配置；不能直接根据原始KD loss大小排名。所有指标取同一最佳checkpoint的eval预测；按Outer Val C-index选轮，非Nested。Teacher Train目标为in-sample而非OOF，队列已多次探索，因此仅为探索性内部比较。\n'
    (HERE/'report.md').write_text(text)
    dump(HERE/'verification.json',dict(complete=True,device='cuda',student_fits=30,teacher_folds=5,
        checkpoint_prediction_sets_replayed=checked,same_teacher_all_methods=True,no_unimodal_weight_initialization=True,
        teacher_targets_train_only=True,metrics_and_auc_recomputed=True,source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
    print('PASS six-method GPU checkpoint and metric audit',flush=True)


if __name__=='__main__':main()
