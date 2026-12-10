"""Versioned thesis comparison. All new fitting and inference run on CUDA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
spec = importlib.util.spec_from_file_location('comparison_v1', BASE / 'run.py')
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)
from cuda_survival import (boosting_candidates, forest_candidates, predict, proximal_path,
                           ridge_candidates, svm_candidates)
from model.radiomics import DeepSurv

DEVICE = torch.device('cuda')
MODELS = ('Ridge-Cox', 'LASSO-Cox', 'Elastic-Net Cox', 'RSF', 'GBSA', 'Survival SVM')
SOURCE_NAMES = {
    'Concatenation': 'Feature Concatenation',
    'Gated Fusion': 'Gated Reweighting + Concatenation',
    'Bilinear Fusion': 'Low-rank Bilinear Fusion',
    'Late Fusion': 'Equal-weight Late Fusion',
}
COUNTS = dict(zip(MODELS, (5, 30, 90, 6, 12, 8), strict=True))
METRICS = v1.METRICS
FOLDS = v1.FOLDS
SEED = 123


def cuda(x, dtype=None):
    return torch.as_tensor(x, device=DEVICE, dtype=dtype)


def cv(c, fold):
    tr, val = v1.indices(c, fold)
    t, e = cuda(c.time.to_numpy(), torch.float32), cuda(c.event.to_numpy(bool))
    return tr, val, t[tr], e[tr], t[val], e[val]


def pairs(t, e):
    return torch.where(e[:, None] & ((t[:, None] < t) | ((t[:, None] == t) & ~e)))


def correct(diff):
    return torch.where(diff.abs() <= 1e-8, .5, (diff > 0).double())


def censoring_survival(t, e, query):
    grid = t.unique(sorted=True)
    at_risk = (t >= grid[:, None]).sum(1)
    tie = t == grid[:, None]
    # Reverse KM counts same-time events before censoring.
    censor = (tie & ~e).sum(1)
    denom = at_risk - (tie & e).sum(1)
    survival = (1 - censor / denom.clamp_min(1).double()).cumprod(0)
    g = torch.cat([survival.new_ones(1), survival])
    return g[torch.searchsorted(grid, query.contiguous(), right=True)]


def metrics(t, e, val_t, val_e, yr, yv):
    i, j = pairs(t, e)
    train = correct(yr[i] - yr[j]).mean()
    i, j = pairs(val_t, val_e)
    score = correct(yv[i] - yv[j])
    output = dict(train_cindex=train.item(), val_cindex=score.mean().item(),
                  val_EE=score[val_e[j]].mean().item(), val_EC=score[~val_e[j]].mean().item())
    for month in (36,60):
        case = val_e & (val_t <= month)
        control = val_t > month
        weight = censoring_survival(t, e, val_t[case]).reciprocal()
        ranked = correct(yv[case, None] - yv[control][None, :])
        output[f'auc_{month}m'] = ((ranked.mean(1)*weight).sum() / weight.sum()).item()
    if any(not np.isfinite(value) for value in output.values()):
        raise FloatingPointError('Nonfinite metric')
    return output


def core_scores(c, idx, fold, slot, split):
    d = v1.THESIS / v1.CORE[slot] / '结果' / f'fold_{fold}/{split}_predictions.csv'
    expected = c.iloc[idx].set_index('pa_id' if slot == 0 else 'ct_id')
    p = pd.read_csv(d, dtype={'case_id': str}).set_index('case_id', verify_integrity=True)
    assert set(p.index) == set(expected.index)
    p = p.loc[expected.index]
    np.testing.assert_array_equal(p['dfs.status'].to_numpy(bool), expected.event.to_numpy(bool))
    np.testing.assert_array_equal(p['dfs.month'].to_numpy(np.float32), expected.time.to_numpy(np.float32))
    return cuda(p.risk_score.to_numpy(), torch.float64)


def audit_core(c, fold, slot):
    tr, va, *targets = cv(c, fold)
    risks = (core_scores(c,tr,fold,slot,'train'), core_scores(c,va,fold,slot,'val'))
    measured = metrics(*targets, *risks)
    summary = pd.read_csv(v1.THESIS / v1.CORE[slot] / '结果/metrics.csv', dtype={'fold':str}).set_index('fold').loc[str(fold)]
    for key in ('train_cindex','val_cindex','auc_36m','auc_60m'):
        np.testing.assert_allclose(measured[key], float(summary[key]), atol=1e-8, rtol=0)
    return measured, risks


def table(subfolder, rows, notes):
    output = HERE / subfolder
    output.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    assert set(df.groupby('model').size()) == {5}
    summary = df.groupby('model', sort=False)[METRICS].mean()
    df.to_csv(output / 'fold_metrics.csv', index=False)
    summary.to_csv(output / 'summary.csv')
    body = f'# {subfolder}\n\n{notes}\n\n' + summary.to_markdown(floatfmt='.4f')
    if 'package_mb' in df:
        complexity = df.groupby('model', sort=False).agg(
            unit=('complexity_unit','first'), count=('complexity_count','mean'),
            trees=('tree_count','mean'), package_mb=('package_mb','mean'), ms=('inference_ms','mean'))
        complexity.to_csv(output / 'complexity.csv')
        body += '\n\n## 完整推理包与 CUDA 单病例推理\n\n' + complexity.to_markdown(floatfmt='.4f')
    (output / 'report.md').write_text(body + '\n')


def reused(c, x):
    rows, sources = [], []
    for slot, name in enumerate(('单模态病理','单模态 CT','本文教师','DeepSurv-style CT Student + Listwise KD')):
        folder = v1.THESIS / v1.CORE[slot]
        cfg = folder / '结果/run_config.yaml'
        entry = {'role':name, 'config':str(cfg.relative_to(v1.ROOT)),
                 'config_sha256':hashlib.sha256(cfg.read_bytes()).hexdigest(), 'folds':[]}
        for fold in FOLDS:
            measured, risks = audit_core(c, fold, slot)
            ckpt = folder / '模型与配置' / f'fold_{fold}/best_model.pth'
            assert ckpt.is_file()
            entry['folds'].append(dict(fold=fold, checkpoint=str(ckpt.relative_to(v1.ROOT)),
                                      sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest()))
            if slot in (1,3):
                model, mean, scale, _ = load_neural(slot,fold)
                for idx, expected in zip(v1.indices(c, fold), risks, strict=True):
                    raw = cuda(x.to_numpy()[idx], torch.float64)
                    with torch.inference_mode():
                        replay = model(((raw-mean)/scale).float())
                    torch.testing.assert_close(replay.double(), expected, atol=2e-5, rtol=2e-5)
            rows.append(dict(model=name, fold=fold, **measured))
        sources.append(entry)
    table('01_模态输入对比', rows, '复用原 pact_v8 五折与四个锁定模型。CUDA 复算原预测。'
          '本文教师为 PAMT Top2、权重 10，学生为 Cox + 10×风险集 Listwise KD，温度 8，含 T² 补偿。')
    fold_csv = BASE / '02_融合策略对比/fold_metrics.csv'
    fusion = pd.read_csv(fold_csv)
    fusion['model'] = fusion.model.replace(SOURCE_NAMES)
    table('02_融合策略对比', fusion.to_dict('records'),
          '复用 V1 的 35 个逐折结果。神经融合训练使用 Cox，没有 PAMT。门控分别重加权后拼接。'
          '双线性融合采用 16 维投影外积，Late Fusion 对训练风险尺度标准化后等权平均。'
          'Token 聚合也随策略变化，因此这是整套融合策略的比较。')
    v1.dump(HERE / 'sources.json', dict(models=sources, reused_fusion=str(fold_csv.relative_to(v1.ROOT)),
           gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, selection='Outer Val C-index'))


def candidates(name, x, time, event):
    if name == 'Ridge-Cox':
        return ridge_candidates(x, time, event)
    if name in ('LASSO-Cox', 'Elastic-Net Cox'):
        return proximal_path(x, time, event, (1.,) if name == 'LASSO-Cox' else (.1,.5,.9))
    if name == 'RSF':
        return forest_candidates(x, time, event, SEED)
    if name == 'GBSA':
        return boosting_candidates(x, time, event, SEED)
    return svm_candidates(x, time, event, SEED)


def work_path(name, fold):
    return HERE / '03_CT生存模型对比' / 'runs' / name / f'fold_{fold}'


def fit(name, fold, c, x):
    tr, va, t, e, tv, ev = cv(c, fold)
    raw = cuda(x.to_numpy(), torch.float64)
    mean = raw[tr].mean(0)
    sd = raw[tr].std(0, correction=0)
    scale = torch.where(sd > 0, sd, 1.)
    a, b = (raw[tr]-mean)/scale, (raw[va]-mean)/scale
    if name in ('RSF','GBSA'):
        a, b = a.float(), b.float()
    i, j = pairs(tv, ev)
    out = work_path(name, fold)
    out.mkdir(parents=True, exist_ok=True)
    rows, best, winner = [], -np.inf, None
    for params, state in candidates(name, a, t, e):
        risk = predict(state, b)
        value = correct(risk[i]-risk[j]).mean().item()
        assert np.isfinite(value)
        rows.append(dict(**params, val_cindex=value))
        if value > best:
            best, winner, selected = value, state, params
    assert len(rows) == COUNTS[name] and winner is not None
    torch.save(dict(mean=mean, scale=scale, model=winner), out / 'pipeline.pt')
    replay = torch.load(out / 'pipeline.pt', map_location=DEVICE, weights_only=True)
    rt, rv = predict(replay['model'], a).double(), predict(replay['model'], b).double()
    values = metrics(t, e, tv, ev, rt, rv)
    np.testing.assert_allclose(values['val_cindex'], best, atol=1e-12)
    np.savez_compressed(out / 'predictions.npz', train=rt.cpu().numpy(), val=rv.cpu().numpy())
    pd.DataFrame(rows).to_csv(out / 'search.csv', index=False)
    v1.dump(out / 'completed.json', dict(model=name, fold=fold, candidates=len(rows), selected=selected,
            gpu=torch.cuda.get_device_name(), training_device='cuda', **values))
    print('COMPLETE',name,fold,best,selected,flush=True)


def load_neural(slot, fold):
    directory = v1.THESIS / v1.CORE[slot] / '模型与配置' / f'fold_{fold}'
    weight, prep = directory / 'best_model.pth', directory / 'preprocessor.joblib'
    model = DeepSurv(413).to(DEVICE).eval()
    model.load_state_dict(torch.load(weight,map_location=DEVICE,weights_only=True))
    scaler = joblib.load(prep).steps[-1][1]
    return model, cuda(scaler.mean_), cuda(scaler.scale_), weight.stat().st_size + prep.stat().st_size


def bench(predict_fn, raw):
    inputs = raw[:32].split(1)
    for row in inputs:
        predict_fn(row)
    spans = []
    for _ in range(7):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        for row in inputs:
            predict_fn(row)
        torch.cuda.synchronize()
        spans.append((time.perf_counter_ns()-start)/len(inputs)/1e6)
    return float(np.median(spans))


@torch.inference_mode()
def summarize(c, x):
    all_rows = []
    raw = cuda(x.to_numpy(), torch.float64)
    for name in (*MODELS,'DeepSurv','DeepSurv-style CT Student + Listwise KD'):
        for fold in FOLDS:
            tr, va, *targets = cv(c, fold)
            trees = None
            if name in MODELS:
                out = work_path(name, fold)
                package = out / 'pipeline.pt'
                p = torch.load(package, map_location=DEVICE, weights_only=True)
                size = package.stat().st_size
                state = p['model']
                with np.load(out / 'predictions.npz') as saved:
                    scores = [cuda(saved[key]) for key in ('train','val')]
                row = json.loads((out / 'completed.json').read_text())
                measured = metrics(*targets,*scores)
                for key in METRICS:
                    np.testing.assert_allclose(measured[key],row[key],atol=1e-10,rtol=0)
                if state['kind'] == 'linear':
                    unit, count = ('coefficients' if name == 'Survival SVM' else 'nonzero coefficients',
                                   state['weight'].numel() if name == 'Survival SVM' else int(torch.count_nonzero(state['weight'])))
                else:
                    unit, count, trees = 'nodes', state['node_count'], state['tree_count']

                def inference(inputs):
                    z = (inputs-p['mean'])/p['scale']
                    return predict(state,z if state['kind']=='linear' else z.float())
            else:
                slot = 1 if name == 'DeepSurv' else 3
                model, mean, scale, size = load_neural(slot, fold)
                measured, scores = audit_core(c, fold, slot)
                unit = 'parameters'
                count = sum(p.numel() for p in model.parameters())

                def inference(inputs):
                    return model(((inputs-mean)/scale).float())
            for idx, expected in zip((tr,va), scores, strict=True):
                torch.testing.assert_close(inference(raw[idx]).double(),expected,atol=2e-5,rtol=2e-5)
            all_rows.append(dict(model=name,fold=fold,complexity_unit=unit,complexity_count=count,
                                 tree_count=trees,package_mb=size/1e6,inference_ms=bench(inference,raw[va]),**measured))
    table('03_CT生存模型对比',all_rows, '使用现有 413 维筛后 Radiomics。无监督全 CT 队列筛选已包含外层验证患者的特征分布，'
          '标准化仅由对应训练折拟合。六类传统模型采用 CUDA 浮点实现，按外层验证 C-index 选参，与神经网络的历史外层选轮口径比较。'
          '这些结果为探索性比较。传统模型完整推理包为 pipeline.pt，神经模型计权重与预处理器。'
          '同一 GPU 预热后单病例推理，计入标准化，无磁盘加载。')


def supervise(c, x):
    status = HERE / 'status.json'
    v1.dump(status,dict(state='verifying_reuse'))
    reused(c,x)
    jobs = [(n,f) for n in MODELS for f in FOLDS if not (work_path(n,f)/'completed.json').exists()]
    v1.dump(status,dict(state='training',reused_stages_complete=True,workers=6,candidate_fits=sum(COUNTS.values())*5))
    logs = HERE / 'logs'
    env = dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def run(job):
        n,f = job
        with (logs / f'{n}_{f}.log').open('w') as out:
            return job,subprocess.call([sys.executable,'-u',__file__,'fit',n,str(f)],
                                       env=env,stdout=out,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(max_workers=6) as pool:
        failures = [job for job,code in pool.map(run,jobs) if code]
    if failures:
        raise RuntimeError(f'Failed CUDA jobs: {failures}')
    v1.dump(status,dict(state='auditing_and_benchmarking',reused_stages_complete=True))
    summarize(c,x)
    v1.dump(status,dict(state='completed',folds=5,n_ct_models=8,new_gpu_folds=30,
                        candidate_fits=sum(COUNTS.values())*5,train_inference_device='cuda'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=('launch','supervise','fit','summarize','reuse'))
    p.add_argument('name',nargs='?',choices=MODELS)
    p.add_argument('fold',nargs='?',type=int,choices=FOLDS)
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required. CPU fitting and inference are disabled.')
    torch.set_num_threads(1)
    if a.task=='launch':
        logs=HERE/'logs'
        logs.mkdir(exist_ok=True)
        with (HERE/'launch.lock').open('x'):
            pass
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (logs/'supervisor.log').open('w') as out:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'supervise'], env=env,stdout=out,
                                  stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        print('CUDA supervisor',proc.pid,flush=True)
        return
    c,x,_=v1.inputs()
    try:
        if a.task=='fit':
            fit(a.name,a.fold,c,x)
        elif a.task=='reuse':
            reused(c,x)
        elif a.task=='summarize':
            summarize(c,x)
        else:
            supervise(c,x)
    except Exception as exc:
        if a.task=='supervise':
            v1.dump(HERE/'status.json',dict(state='failed',reason=repr(exc)))
        raise


if __name__=='__main__':
    main()
