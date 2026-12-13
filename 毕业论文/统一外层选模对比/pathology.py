"""Pathology MIL comparison on the locked Pact v8 cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from dataset import Path_Dataset, cox_batch_sizes, cv_fold_indices
from loss import cox_loss
from model.gabmil_cox import GABMIL
from model.meanpool_cox import MeanPool
from utils import seed_everything

ARMS = {'MeanPool': MeanPool, 'GABMIL': GABMIL}
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']
SEED = 123


class MHAttnSurv(nn.Module):
    """Eight learned query heads with unprojected, split value channels."""

    def __init__(self, in_dim=1280, dropout=.25):
        super().__init__()
        self.projection = nn.Linear(in_dim, 512)
        self.key = nn.Sequential(nn.Linear(512, 512, bias=False), nn.Dropout(dropout), nn.ReLU())
        self.query = nn.Parameter(torch.empty(8, 64))
        bound = 512 ** -0.5
        nn.init.uniform_(self.query, -bound, bound)
        self.risk_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 1, bias=False))

    def forward(self, features):
        values = self.projection(features)
        keys = self.key(values).unflatten(-1, (8, 64))
        scores = (keys * self.query).sum(dim=-1)
        weights = scores.softmax(dim=1)
        pooled = (weights.unsqueeze(-1) * values.unflatten(-1, (8, 64))).sum(dim=1).flatten(1)
        return self.risk_head(pooled).squeeze(-1), pooled, weights


ARMS['MHAttnSurv'] = MHAttnSurv


def cohort():
    data = Path_Dataset(ROOT / 'data/pact_v8/eagle_top25', 64, 1280)
    cols = ['pa_id', 'ct_id', 'time', 'event', 'split']
    reference = pd.read_csv(HERE.parent / '配对患者与五折划分.csv', dtype={'pa_id': str, 'ct_id': str})
    pd.testing.assert_frame_equal(data.samples[cols], reference[cols], check_dtype=False)
    if len(data) != 721 or data.samples.event.sum() != 251 or not data.samples.ct_id.is_unique:
        raise ValueError('Unexpected v8 cohort')
    return data


def score(predictions):
    return concordance_index_censored(predictions.event.to_numpy(bool),
                                       predictions.time, predictions.risk)[0]


def metrics(train, val):
    def target(frame):
        return Surv.from_arrays(frame.event.to_numpy(bool), frame.time.to_numpy())

    auc, _ = cumulative_dynamic_auc(target(train), target(val), val.risk, [36., 60.])
    return dict(zip(METRICS, map(float, [score(train), score(val), *auc]), strict=True))


def train_fold(arm, fold, samples, features):
    out = HERE / 'runs' / arm / f'fold_{fold}'
    if (out / 'completed.json').is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    train, val = cv_fold_indices(samples, fold)
    time = torch.as_tensor(samples.time.to_numpy(), dtype=torch.float32, device='cuda')
    event = torch.as_tensor(samples.event.to_numpy(), device='cuda')

    @torch.inference_mode()
    def predictions(model, indices):
        model.eval()
        tensor = torch.as_tensor(indices, device='cuda')
        risk = torch.cat([model(features[part])[0] for part in tensor.split(32)]).cpu().numpy()
        frame = samples.iloc[indices][['pa_id', 'time', 'event']].copy()
        frame['time'] = frame.time.astype('float32')
        return frame.assign(risk=risk)

    def fit_model(fit, stop):
        seed_everything(SEED)
        model = ARMS[arm](in_dim=1280, dropout=.25).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
        generator = torch.Generator(device='cuda').manual_seed(SEED)
        indices = torch.as_tensor(fit, device='cuda')
        sizes = cox_batch_sizes(len(fit), 32)
        best, best_epoch, best_state = -np.inf, 0, None
        for epoch in range(1, 31):
            model.train()
            order = torch.randperm(len(fit), generator=generator, device='cuda')
            for batch in indices[order].split(sizes):
                optimizer.zero_grad(set_to_none=True)
                loss = cox_loss(model(features[batch])[0], time[batch], event[batch])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{arm}, fold {fold}, epoch {epoch}')
                loss.backward()
                optimizer.step()
            value = score(predictions(model, stop))
            history.append(value)
            if value > best:
                best, best_epoch = value, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch - best_epoch >= 10:
                break
        model.load_state_dict(best_state)
        return model, best_epoch

    history = []
    model, selected = fit_model(train, val)
    pd.DataFrame({'epoch': range(1, len(history) + 1), 'val_cindex': history}).to_csv(
        out / 'selection.csv', index=False)
    train_risk, val_risk = predictions(model, train), predictions(model, val)
    for split, frame in [('train', train_risk), ('val', val_risk)]:
        frame.to_csv(out / f'{split}_predictions.csv', index=False)
    torch.save(model.state_dict(), out / 'weights.pt')
    record = dict(model=arm, fold=fold, selected_epoch=selected,
                  device='cuda', gpu=torch.cuda.get_device_name(), n_train=len(train), n_val=len(val),
                  train_events=int(samples.event.iloc[train].sum()), val_events=int(samples.event.iloc[val].sum()),
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  **metrics(train_risk, val_risk))
    temporary = out / 'completed.tmp'
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(out / 'completed.json')
    print(f'{arm} fold {fold} complete | selected epoch {selected}', flush=True)


def report(samples):
    rows = []
    for arm in ARMS:
        for fold in range(5):
            folder = HERE / 'runs' / arm / f'fold_{fold}'
            row = json.loads((folder / 'completed.json').read_text())
            if (row['model'], row['fold'], row['device']) != (arm, fold, 'cuda'):
                raise ValueError(f'Unexpected run metadata in {folder}')
            frames = []
            for split, indices in zip(('train', 'val'), cv_fold_indices(samples, fold), strict=True):
                frame = pd.read_csv(folder / f'{split}_predictions.csv', dtype={'pa_id': str})
                expected = samples.iloc[indices]
                np.testing.assert_array_equal(frame.pa_id, expected.pa_id)
                np.testing.assert_array_equal(frame.event, expected.event)
                np.testing.assert_array_equal(frame.time.astype('float32'), expected.time.astype('float32'))
                frame['time'] = frame.time.astype('float32')
                frames.append(frame)
            np.testing.assert_allclose(list(metrics(*frames).values()), [row[k] for k in METRICS], atol=1e-8, rtol=0)
            curve = pd.read_csv(folder / 'selection.csv')
            selected = curve.loc[curve.val_cindex.idxmax()]
            assert int(selected.epoch) == row['selected_epoch']
            np.testing.assert_allclose(selected.val_cindex, row['val_cindex'], atol=1e-8, rtol=0)
            rows.append(row)
    path = pd.DataFrame(rows).assign(input='WSI')
    names = {'E01': 'ABMIL', 'E02': 'DeepSurv-style Cox-only', 'E11': 'KD-KL（本文）'}
    archive = pd.read_csv(HERE.parent / '逐折结果.csv')
    ct = archive.loc[archive.method.isin(names), ['method', 'fold', *METRICS]].copy()
    ct = ct.assign(model=ct.method.map(names),
                   input=np.where(ct.method.eq('E01'), 'WSI', 'Radiomics'),
                   parameters=np.where(ct.method.eq('E01'), 853250, 61313)).drop(columns='method')
    frame = pd.concat([path, ct], ignore_index=True)
    if any(sorted(group.fold) != list(range(5)) for _, group in frame.groupby('model')):
        raise ValueError('Expected five folds per model')
    frame.to_csv(HERE / 'pathology_folds.csv', index=False)
    groups = frame.groupby(['model', 'input'], sort=False)
    means = groups[[*METRICS, 'parameters']].mean()
    sd = groups[METRICS].std(ddof=1)
    means.join(sd.add_suffix('_sd')).to_csv(HERE / 'pathology_summary.csv')
    table = means.copy()
    for key in METRICS:
        table[key] = [f'{m:.4f} ± {s:.4f}' for m, s in zip(means[key], sd[key], strict=True)]
    table.parameters = table.parameters.astype(int)
    (HERE / 'pathology_report.md').write_text(
        '# 病理单模态 MIL 对比\n\n'
        'Pact v8 共 721 例、251 个 DFS 事件。病理输入固定为 EAGLE Top25 的 Virchow2 CLS 原始特征。'
        '各模型在对应训练折拟合，按验证折 C-index 选轮。ABMIL 及两个 CT 参照来自论文主实验。'
        '验证折同时用于选模和评价，结果为内部验证性能。'
        '各性能指标均为五折均值 ± 标准差。'
        '参数量仅统计预测网络，特征提取成本另计。\n\n'
        + table.reset_index().to_markdown(index=False)
        + '\n\n[性能与参数量](performance_complexity.svg) · [逐折结果](pathology_folds.csv)\n', encoding='utf-8')
    fig, ax = plt.subplots(figsize=(8, 4))
    offsets = {'MeanPool': (-8, -12), 'ABMIL': (-8, 8), 'GABMIL': (8, 8), 'MHAttnSurv': (8, -12),
               'DeepSurv-style Cox-only': (8, -12), 'KD-KL（本文）': (8, 8)}
    styles = {'WSI': ('o', '#24638a'), 'DeepSurv-style Cox-only': ('s', '#777777'), 'KD-KL（本文）': ('D', '#ae4e2a')}
    for (model, modality), row in means.iterrows():
        marker, color = styles['WSI' if modality == 'WSI' else model]
        label = {'KD-KL（本文）': 'CT KD-KL', 'DeepSurv-style Cox-only': 'CT DeepSurv'}.get(model, model)
        ax.scatter(row.parameters, row.val_cindex, c=color, marker=marker, s=45)
        dx, dy = offsets[model]
        ax.annotate(label, (row.parameters, row.val_cindex), xytext=(dx, dy), textcoords='offset points',
                    ha='left' if dx > 0 else 'right', fontsize=9)
    ax.set(xscale='log', xlabel='Trainable prediction parameters', ylabel='Validation C-index')
    ax.grid(axis='y', alpha=.25)
    ax.margins(x=.23, y=.25)
    fig.savefig(HERE / 'performance_complexity.svg', bbox_inches='tight')
    plt.close(fig)
    print('Verified 15 GPU-trained pathology folds and assembled 30 fold records.', flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--report-only', action='store_true')
    mode.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    data = cohort()
    if args.arm:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for pathology training')
        bags = [data[i][0] for i in range(len(data))]
        if {tuple(bag.shape) for bag in bags} != {(25, 1280)}:
            raise ValueError('Expected exactly 25 Virchow2 CLS features for each patient')
        features = torch.stack(bags).cuda()
        for fold in range(5):
            train_fold(args.arm, fold, data.samples, features)
        return
    if not args.report_only:
        logs = HERE / 'logs'
        logs.mkdir(exist_ok=True)

        def worker(arm):
            with (logs / f'{arm}.log').open('a') as log:
                subprocess.run([sys.executable, '-u', __file__, '--arm', arm],
                               stdout=log, stderr=subprocess.STDOUT, check=True)

        with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
            list(pool.map(worker, ARMS))
    report(data.samples)


if __name__ == '__main__':
    main()
