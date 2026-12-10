"""Repeat the legacy CT baselines with upstream constructor defaults."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from run import bench, v1

from cuda_survival import Cox
from utils import seed_everything

CLASSIC = ('Elastic-Net Cox', 'RSF', 'GBSA')
SURV = 'DeepSurv (API defaults)'
SEED = 123


def build_linear():
    model = torch.nn.Linear(413, 1).cuda()
    torch.nn.init.xavier_uniform_(model.weight)
    torch.nn.init.zeros_(model.bias)
    return model


def fit(name, fold):
    cohort, features, cfg = v1.inputs()
    tr, va = v1.indices(cohort, fold)
    y_train = v1.endpoints(cohort, tr)
    raw = features.to_numpy()
    scaler = StandardScaler().fit(raw[tr])
    data = scaler.transform(raw)
    use_gpu = name == SURV
    out = HERE / 'runs' / ('cuda' if use_gpu else 'official_cpu') / name / f'fold_{fold}'
    if (out / 'completed.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    configuration = {}
    weight_mb = None

    if use_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for this fit')
        x = torch.as_tensor(data, device='cuda', dtype=torch.float64)
        t = torch.as_tensor(y_train['time'].copy(), device='cuda')
        e = torch.as_tensor(y_train['event'].copy(), device='cuda')
        raw_cuda = torch.as_tensor(raw, dtype=torch.float64, device='cuda')
        mean = torch.as_tensor(scaler.mean_, device='cuda')
        scale = torch.as_tensor(scaler.scale_, device='cuda')
        model = build_linear()
        cox = Cox(x[tr].float(), t, e)
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg['lr'], momentum=0.9, nesterov=True)
        for _ in range(500):
            optimizer.zero_grad(set_to_none=True)
            objective = cox.loss_gradient(model(cox.x).ravel())[0] / e.sum()
            if not objective.isfinite():
                raise FloatingPointError('DeepSurv objective is nonfinite')
            objective.backward()
            optimizer.step()
        model.eval()
        state = model.state_dict()
        count, unit = sum(p.numel() for p in model.parameters()), 'parameters'
        configuration = dict(hidden_layers_sizes=None, dropout=None, batch_norm=False, epochs=500,
                             learning_rate=cfg['lr'], optimizer='Nesterov SGD', momentum=0.9,
                             cox_ties='Breslow', L1_reg=0.0, L2_reg=0.0)

        def inference(inputs):
            return model(((inputs - mean) / scale).float()).ravel()

        weight = out / 'weights.pt'
        torch.save(state, weight)
        weight_mb = weight.stat().st_size / 1e6
        package = out / 'pipeline.pt'
        torch.save(dict(state=state, mean=mean, scale=scale), package)
        with torch.inference_mode():
            risk_train, risk_val = (inference(raw_cuda[idx]).cpu().numpy() for idx in (tr, va))
            latency = bench(inference, raw_cuda[va[:32]])
        device = 'cuda'
    else:
        estimator = {
            'Elastic-Net Cox': CoxnetSurvivalAnalysis(),
            'RSF': RandomSurvivalForest(random_state=SEED),
            'GBSA': GradientBoostingSurvivalAnalysis(random_state=SEED),
        }[name].fit(data[tr], y_train)
        configuration = estimator.get_params()
        if name == 'Elastic-Net Cox':
            count, unit = np.count_nonzero(estimator.coef_[:, -1]), 'nonzero coefficients'
            configuration['alpha_used'] = float(estimator.alphas_[-1])
        else:
            count = sum(tree.tree_.node_count for tree in estimator.estimators_.flat) if name == 'GBSA' else sum(
                tree.tree_.node_count for tree in estimator.estimators_
            )
            unit = 'nodes'
        package = out / 'pipeline.joblib'
        joblib.dump((scaler, estimator), package)
        restored_scaler, restored_estimator = joblib.load(package)

        risk_train, risk_val = (
            restored_estimator.predict(restored_scaler.transform(raw[idx])) for idx in (tr, va)
        )
        np.testing.assert_allclose(risk_val, estimator.predict(data[va]), atol=1e-10)
        latency = None
        device = 'cpu'

    for split, idx, risk in (('train', tr, risk_train), ('val', va, risk_val)):
        frame = cohort.iloc[idx][['ct_id', 'time', 'event']].assign(risk_score=risk)
        frame.to_csv(out / f'{split}_predictions.csv', index=False)
    scores = v1.metrics(cohort, fold, risk_train, risk_val)
    v1.dump(out / 'completed.json', dict(model=name, fold=fold, device=device, configuration=configuration,
            count=int(count), unit=unit, weight_mb=weight_mb, package_mb=package.stat().st_size/1e6,
            inference_ms=latency, **scores))
    print(name, fold, device, f'Val C-index {scores["val_cindex"]:.4f}', flush=True)


def worker(name):
    for fold in v1.FOLDS:
        subprocess.run([sys.executable, __file__, '--model', name, '--fold', str(fold)], check=True)


def time_cpu_models(cohort, features, output):
    raw = features.to_numpy()
    for path in output.glob('runs/official_cpu/*/fold_*/completed.json'):
        row = json.loads(path.read_text())
        _, va = v1.indices(cohort, row['fold'])
        scaler, estimator = joblib.load(path.with_name('pipeline.joblib'))

        def inference(inputs):
            return estimator.predict((inputs - scaler.mean_) / scaler.scale_)

        expected = pd.read_csv(path.with_name('val_predictions.csv'), dtype={'ct_id':str})
        np.testing.assert_array_equal(expected.ct_id, cohort.iloc[va].ct_id)
        np.testing.assert_allclose(inference(raw[va]), expected.risk_score, atol=1e-10, rtol=1e-10)
        inputs = np.split(raw[va[:32]], 32)
        for sample in inputs:
            inference(sample)
        elapsed = []
        for _ in range(7):
            start = time.perf_counter_ns()
            for sample in inputs:
                inference(sample)
            elapsed.append((time.perf_counter_ns() - start) / len(inputs) / 1e6)
        row['inference_ms'] = float(np.median(elapsed))
        v1.dump(path, row)


def report():
    cohort, features, _ = v1.inputs()
    time_cpu_models(cohort, features, HERE)
    rows = [json.loads(path.read_text()) for path in HERE.glob('runs/*/*/fold_*/completed.json')]
    data = pd.DataFrame(rows)
    if data.empty:
        return
    data.to_csv(HERE / 'fold_metrics.csv', index=False)
    cols = [*v1.METRICS, 'count', 'weight_mb', 'package_mb', 'inference_ms']
    ready = data.groupby(['model', 'device']).fold.transform('nunique').eq(5)
    defaults = data[ready].groupby(['model', 'device'], sort=False)[cols].mean()
    defaults.to_csv(HERE / 'summary.csv')
    expanded = pd.read_csv(HERE.parent / '扩展对比' / 'summary.csv')
    expanded['device'] = 'cuda'
    expanded['complexity_unit'] = 'parameters'
    expanded.loc[expanded.model.eq('DeepSurv'), 'model'] = 'DeepSurv (matched to CT student)'
    default_rows = defaults.reset_index().rename(columns={'count': 'complexity_count'})
    units = data.drop_duplicates('model').set_index('model')['unit']
    default_rows['complexity_unit'] = default_rows.model.map(units)
    default_rows['group'] = np.where(default_rows.model.eq(SURV), '轻量深度 Radiomics', '传统 Radiomics')
    revised = pd.concat([expanded[~expanded.model.isin(CLASSIC)], default_rows], ignore_index=True)
    revised['group'] = pd.Categorical(revised.group, ['传统 Radiomics', '轻量深度 Radiomics', '三维 CT 影像'], ordered=True)
    revised = revised.sort_values('group', kind='stable')
    revised.to_csv(HERE / 'comparison_summary.csv', index=False)

    unique = revised.drop_duplicates('model').copy()
    columns = ['model', 'complexity_count', 'complexity_unit', 'weight_mb', 'package_mb', 'inference_ms', 'device']
    unique[columns].to_csv(HERE / 'complexity.csv', index=False)
    evaluation = ['group', 'model', 'train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']
    (HERE / 'report.md').write_text(
        '# 实验三 CT 生存模型对比\n\n'
        '以下为同一 pact_v8 五折的均值。CT 学生在三维影像组中复用相同结果。\n\n'
        + revised[evaluation].to_markdown(index=False, floatfmt='.4f', missingval='—')
        + '\n\n## 模型复杂度和推理耗时\n\n'
        '神经网络报告可训练参数，Elastic-Net Cox 报告非零系数，树模型报告节点数。'
        '复杂度和大小均取五折平均，1 MB = 1,000,000 字节。'
        '传统模型报告含预处理器的序列化包，神经模型另报权重文件。'
        'Elastic-Net Cox 序列化包包括完整正则化路径。'
        '推理计时从准备好的 ROI 或 Radiomics 开始，不包含上游影像处理。'
        'CPU 和 GPU 耗时分别按记录设备解读。\n\n'
        + unique[columns].to_markdown(index=False, floatfmt='.4f', missingval='—')
        + '\n'
    )



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=(*CLASSIC, SURV))
    parser.add_argument('--fold', type=int, choices=v1.FOLDS)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.report:
        report()
        return
    if args.model:
        if args.fold is None:
            parser.error('--model requires --fold')
        fit(args.model, args.fold)
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, (*CLASSIC, SURV)))
    report()


if __name__ == '__main__':
    main()
