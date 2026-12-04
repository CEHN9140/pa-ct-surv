"""Recompute every GPU rerun's saved predictions before publishing thesis tables."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
HERE=Path(__file__).resolve().parent
THESIS=HERE.parent
COMPARE=THESIS/'第三章对比实验'
sys.path[:0]=[str(THESIS.parent),str(COMPARE),str(HERE)]
import protocol,summarize
from worker import CORE,paths


def main():
    c,_,_,_=protocol.inputs()
    rows=[]
    names=dict(protocol.NAMES,E11='CT student Listwise KL T8 weight10')
    for method in [*protocol.NAMES,'E11']:
        ids=[]
        assert (HERE/'completed'/f'{method}.json').exists()
        for fold in range(5):
            folder=COMPARE/'results'/method/'seed_123'/f'fold_{fold}'
            assert (folder/'complete.json').exists()
            p=pd.read_csv(folder/'predictions.csv',dtype={'patient_id':str})
            for split in ['train','val']:
                d=p[p.split.eq(split)]
                expected=c[c.split.eq(fold) if split=='val' else c.split.ne(fold)].set_index('ct_id')
                assert set(d.patient_id)==set(expected.index) and d.patient_id.is_unique
                ref=expected.loc[d.patient_id]
                assert np.array_equal(d.event,ref.event) and np.allclose(d.time,ref.time)
                if split=='val':ids.extend(d.patient_id)
            calc=protocol.metrics(p[p.split.eq('train')],p[p.split.eq('val')])
            saved=json.loads((folder/'metrics.json').read_text())
            for k,v in calc.items():
                if v is not None:assert np.isclose(v,saved[k],atol=1e-7),(method,fold,k)
            rows.append(dict(method=method,name=names[method],fold=fold,**calc))
        assert len(ids)==len(set(ids))==721
    table=pd.DataFrame(rows)
    table.to_csv(HERE/'fold_metrics.csv',index=False)
    keys=['train_cindex','val_cindex','auc_36m','auc_60m','val_EE_cindex','val_EC_cindex']
    summary=table.groupby(['method','name'])[keys].agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary.to_csv(HERE/'summary.csv')
    summarize.main()
    report=COMPARE/'report.md'
    text=report.read_text()
    text=text[:text.rfind('\n\nE01/E02/E10')] if '\n\nE01/E02/E10' in text else text
    report.write_text(text+'\n\n本轮所有神经网络均在同一GPU由新初始化完整重训；E01/E02/E10与核心模型共享本轮结果。E05仅按新病理和CT预测做固定等权标准化风险融合。没有复用旧CPU或旧GPU模型结果。Outer Val C-index选轮，非Nested CV。\n')
    protocol.dump(COMPARE/'final_validation.json',dict(complete=True,device='cuda',methods=10,
        model_folds=50,new_training_fits=45,reused_old_model_folds=0,fixed_fusion_folds=5))
    core=table[table.method.isin(CORE)]
    core.to_csv(THESIS/'逐折结果.csv',index=False)
    avg=core.groupby('method')[['train_cindex','val_cindex','auc_36m','auc_60m']].mean().reindex(CORE)
    avg.insert(0,'模型',[CORE[m] for m in avg.index])
    avg.to_csv(THESIS/'结果汇总.csv',index=False)
    metadata=[];predictions=[]
    for method,name in CORE.items():
        result,ckpt=paths(method)
        cfg=yaml.safe_load((result/'run_config.yaml').read_text())
        assert cfg['device']=='cuda'
        metadata.append(dict(模型=name,训练配置=cfg,结果源目录=str(result),权重源目录=str(ckpt)))
        for fold in range(5):
            p=pd.read_csv(COMPARE/'results'/method/'seed_123'/f'fold_{fold}'/'predictions.csv',dtype={'patient_id':str})
            predictions.append(p[p.split.eq('val')].assign(model=name))
    (THESIS/'模型来源与配置.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False))
    pd.concat(predictions).to_csv(THESIS/'验证集预测_四模型.csv',index=False)
    (THESIS/'README.md').write_text('# 毕业论文：统一GPU重训结果\n\n'+avg.to_markdown(index=False,floatfmt='.4f')+
        '\n\n所有模型新初始化并在GPU训练，学生使用本轮对应折教师。原v8五折、Outer Val C-index选轮，非Nested CV。详见GPU统一重训/README.md及第三章对比实验/report.md。\n')
    protocol.dump(HERE/'verification.json',dict(complete=True,device='cuda',methods=11,model_folds=55,
        new_neural_training_fits=50,fixed_late_fusion_folds=5,patients_per_oof=721))
    protocol.dump(THESIS/'完成记录.json',dict(complete=True,device='cuda',core_models=4,comparison_models=10,
        shared_core_comparisons=['E01','E02','E10'],verification='GPU统一重训/verification.json'))


if __name__=='__main__':main()
