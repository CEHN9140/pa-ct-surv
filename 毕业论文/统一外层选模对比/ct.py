"""Assemble the locked v8 CT comparison using outer validation selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
import torch

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
ROOT = THESIS.parent
ARCHIVE = THESIS / '第三章对比实验/Comparison_V2/03_CT生存模型对比'
sys.path.insert(0, str(ROOT))
from dataset import cv_fold_indices

spec = importlib.util.spec_from_file_location('ct_supplement', THESIS / 'CT补充对比/run.py')
supplement = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supplement)

ARM = 'PC-Hazard'
TRADITIONAL = ('Elastic-Net Cox', 'GBSA', 'RSF')
IMAGES = ('3D ResNet-18 + Cox', '3D DenseNet-121 + Cox', '3D MobileNetV2 + Cox')
CORE = {'E02': 'DeepSurv', 'E11': 'KD-KL（本文）'}
METRICS = supplement.METRICS


def observed_metrics(cohort, train, val, train_risk, val_risk, horizon_risks):
    def target(idx):
        return Surv.from_arrays(cohort.event.iloc[idx].to_numpy(bool),
                                cohort.time.iloc[idx].to_numpy(np.float32))

    fit, held = target(train), target(val)
    auc, _ = cumulative_dynamic_auc(fit, held, horizon_risks, [36., 60.])
    values = [concordance_index_censored(y['event'], y['time'], risk)[0]
              for y, risk in ((fit, train_risk), (held, val_risk))]
    return dict(zip(METRICS, map(float, [*values, *auc]), strict=True))


def fit(fold):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cohort, x, _ = supplement.inputs()
    train, val = cv_fold_indices(cohort, fold)
    folder = HERE / 'runs' / ARM / f'fold_{fold}'
    if (folder / 'completed.json').exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    time = torch.as_tensor(cohort.time.to_numpy(), dtype=torch.float32, device='cuda')
    event = torch.as_tensor(cohort.event.to_numpy(bool), device='cuda')
    model = supplement.FoldFit(ARM, x.to_numpy(), time, event, train)
    best, selected = -np.inf, 0
    history = []
    for epoch in range(1, 31):
        model.epoch()
        risk = model.predict(val)
        value = concordance_index_censored(cohort.event.iloc[val].to_numpy(bool),
                                           cohort.time.iloc[val].to_numpy(np.float32), risk[:, 0])[0]
        history.append(dict(epoch=epoch, val_cindex=value))
        if value > best:
            best, selected, val_risk = value, epoch, risk
            train_risk = model.predict(train)
            torch.save(dict(model=model.model.state_dict(), mean=torch.from_numpy(model.scaler.mean_),
                            scale=torch.from_numpy(model.scaler.scale_), grid=model.cuts.cpu()),
                       folder / 'package.pt')
        if epoch - selected >= 10:
            break
    pd.DataFrame(history).to_csv(folder / 'selection.csv', index=False)
    for split, idx, risk in [('train', train, train_risk), ('val', val, val_risk)]:
        frame = cohort.iloc[idx][['ct_id', 'time', 'event']].copy()
        frame[['risk_score', 'risk_36m', 'risk_60m']] = risk
        frame.to_csv(folder / f'{split}_predictions.csv', index=False)
    supplement.dump(folder / 'completed.json', dict(
        model=ARM, fold=fold, best_epoch=selected, device='cuda', gpu=torch.cuda.get_device_name(),
        complexity_unit='parameters', complexity_count=sum(p.numel() for p in model.model.parameters()),
        package_mb=(folder / 'package.pt').stat().st_size / 1e6,
        **observed_metrics(cohort, train, val, train_risk[:, 0], val_risk[:, 0], val_risk[:, 1:]),
    ))


def read_predictions(folder, cohort, indices, split):
    frame = pd.read_csv(folder / f'{split}_predictions.csv', dtype={'ct_id': str})
    expected = cohort.iloc[indices]
    np.testing.assert_array_equal(frame.ct_id, expected.ct_id)
    np.testing.assert_array_equal(frame.event, expected.event)
    np.testing.assert_array_equal(frame.time.astype('float32'), expected.time.astype('float32'))
    return frame[['risk_score', 'risk_36m', 'risk_60m']].to_numpy(dtype=np.float32)


def report():
    cohort, _, _ = supplement.inputs()
    classic = pd.read_csv(ARCHIVE / 'fold_metrics.csv').set_index(['model', 'fold'])
    candidates = pd.read_csv(ARCHIVE / 'selected_parameters.csv').set_index(['model', 'fold'])
    core = pd.read_csv(THESIS / '逐折结果.csv').set_index(['method', 'fold'])
    rows = []
    for fold in range(5):
        train, val = cv_fold_indices(cohort, fold)
        for arm in TRADITIONAL:
            folder = ARCHIVE / 'runs' / arm / f'fold_{fold}'
            row = classic.loc[arm, fold].to_dict()
            selected = candidates.loc[arm, fold]
            search = pd.read_csv(folder / 'search.csv')
            assert len(search) == selected.candidates
            np.testing.assert_allclose([row['val_cindex'], selected.val_cindex], search.val_cindex.max())
            with np.load(folder / 'predictions.npz') as risks:
                replay = observed_metrics(cohort, train, val, risks['train'], risks['val'], risks['val'])
            np.testing.assert_allclose([row[k] for k in METRICS], list(replay.values()), atol=1e-7, rtol=0)
            rows.append(dict(row, model=arm, fold=fold, candidates=selected.candidates,
                             selected=selected.selected, device='cuda', source='Comparison V2'))
        for arm in ('DeepHit', *IMAGES, ARM):
            if arm == ARM:
                folder = HERE / 'runs' / arm / f'fold_{fold}'
                curve = 'selection.csv'
            else:
                folder = ARCHIVE / '扩展对比/runs' / arm / f'fold_{fold}'
                curve = 'training_curves.csv'
            row = json.loads((folder / 'completed.json').read_text())
            assert (row['model'], row['fold'], row['device']) == (arm, fold, 'cuda')
            history = pd.read_csv(folder / curve)
            best = history.loc[history.val_cindex.idxmax()]
            assert row['best_epoch'] == int(best.epoch)
            np.testing.assert_allclose(row['val_cindex'], best.val_cindex, atol=1e-8, rtol=0)
            rt = read_predictions(folder, cohort, train, 'train')
            rv = read_predictions(folder, cohort, val, 'val')
            replay = observed_metrics(cohort, train, val, rt[:, 0], rv[:, 0], rv[:, 1:])
            np.testing.assert_allclose([row[k] for k in METRICS], list(replay.values()), atol=1e-7, rtol=0)
            rows.append(dict(row, model='DeepHitSingle' if arm == 'DeepHit' else arm,
                             candidates=len(history), source='本次补跑' if arm == ARM else 'Comparison V2 扩展对比'))
        for method, name in CORE.items():
            row = core.loc[(method, fold), METRICS].to_dict()
            entry = name if method == 'E02' else 'DeepSurv-style CT Student + Listwise KD'
            package = classic.loc[(entry, fold), 'package_mb']
            rows.append(dict(row, model=name, fold=fold, device='cuda', complexity_unit='parameters',
                             complexity_count=61313, package_mb=package, source='论文主实验'))
    frame = pd.DataFrame(rows)
    order = [*TRADITIONAL, 'DeepSurv', ARM, 'DeepHitSingle', *IMAGES, CORE['E11']]
    assert set(frame.model) == set(order)
    assert all(sorted(group.fold) == list(range(5)) for _, group in frame.groupby('model'))
    frame['input'] = np.where(frame.model.isin(IMAGES), '64³ CT ROI', 'Radiomics')
    frame['model'] = pd.Categorical(frame.model, categories=order, ordered=True)
    frame = frame.sort_values(['model', 'fold'])
    columns = ['model', 'fold', 'input', 'source', 'device', *METRICS, 'complexity_unit',
               'complexity_count', 'package_mb', 'candidates', 'best_epoch', 'selected']
    frame[columns].to_csv(HERE / 'ct_folds.csv', index=False)
    group = frame.groupby(['model', 'input'], observed=True, sort=False)
    means = group[[*METRICS, 'complexity_count', 'package_mb']].mean()
    sd = group[METRICS].std(ddof=1)
    means.join(sd.add_suffix('_sd')).join(group.complexity_unit.first()).to_csv(HERE / 'ct_summary.csv')
    table = means.copy()
    for key in METRICS:
        table[key] = [f'{m:.4f} ± {s:.4f}' for m, s in zip(means[key], sd[key], strict=True)]
    table.insert(4, 'complexity_unit', group.complexity_unit.first())
    (HERE / 'ct_report.md').write_text(
        '# CT 生存模型对比\n\n'
        '所有模型使用原 Pact v8 五折，按各验证折 C-index 选择参数或轮次并报告该验证折结果。'
        '标准化参数只由训练折估计。传统模型复用 Comparison V2 的 CUDA 实现，'
        'Elastic-Net Cox、GBSA 和 RSF 分别比较 90、12 和 6 个既有候选。'
        'DeepHitSingle 和三种三维模型复用历史验证选轮结果。PC-Hazard 本次补跑。'
        'DeepSurv 与 KD-KL 引用论文主实验指标，推理包大小复用同期存档。'
        '结果为五折均值 ± 样本标准差。验证折同时用于选模和评价，属于内部验证性能。\n\n'
        + table.reset_index().to_markdown(index=False, floatfmt='.4f')
        + '\n\n[逐折指标和选模记录](ct_folds.csv)\n', encoding='utf-8')
    print('Verified and assembled 50 CT fold records.')


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fold', type=int, choices=range(5))
    mode.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.fold is not None:
        fit(args.fold)
        return
    if not args.report_only:
        logs = HERE / 'logs'
        logs.mkdir(exist_ok=True)

        def worker(fold):
            with (logs / f'PC-Hazard_{fold}.log').open('a') as log:
                subprocess.run([sys.executable, '-u', __file__, '--fold', str(fold)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(worker, range(5)))
    report()


if __name__ == '__main__':
    main()
