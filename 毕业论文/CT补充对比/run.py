"""Nested Radiomics comparisons for capacity, Cox-Time and PC-Hazard."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tests/77_teacher_seed_ensemble'))
from protocol import dump, inputs, partition, roles_info

from loss import cox_loss
from model.radiomics import DeepSurv
from utils import seed_everything

WIDTHS = {f'MLP-{n}': (n, n // 2) for n in (32, 64, 128, 256, 512)}
ARMS = (*WIDTHS, 'Cox-Time', 'PC-Hazard')
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


def model_for(arm):
    if arm in WIDTHS:
        return DeepSurv(413, hidden_dims=WIDTHS[arm])
    blocks = []
    for width in (414 if arm == 'Cox-Time' else 413, 32):
        layer = nn.Linear(width, 32)
        nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
        blocks.extend((layer, nn.ReLU(), nn.BatchNorm1d(32), nn.Dropout(.1)))
    return nn.Sequential(*blocks, nn.Linear(32, 1 if arm == 'Cox-Time' else 9, bias=arm != 'Cox-Time'))


def batch_indices(indices):
    batches = list(indices[torch.randperm(len(indices), device=indices.device)].split(32))
    if len(batches[-1]) < 32 and len(batches) > 1:
        batches[-2:] = [torch.cat(batches[-2:])]
    return batches


def cox_time_matrix(model, features, grid):
    outputs = []
    for values in grid.split(16):
        length, n = len(values), len(features)
        repeated = features.repeat(length, 1)
        time = values.repeat_interleave(n).reshape(-1, 1)
        outputs.append(model(torch.cat((repeated, time), dim=1)).reshape(length, n))
    return torch.cat(outputs)


class FoldFit:
    def __init__(self, arm, features, time, event, training):
        self.arm, self.time, self.event = arm, time, event
        self.train = torch.as_tensor(training, device='cuda')
        self.scaler = StandardScaler().fit(features[training])
        self.x = torch.as_tensor(self.scaler.transform(features), dtype=torch.float32, device='cuda')
        seed_everything(123)
        self.model = model_for(arm).cuda()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4, weight_decay=5e-4)
        durations = time[self.train]
        self.days_mean, self.days_scale = durations.mean(), durations.std(unbiased=False)
        self.cuts = torch.linspace(0., durations.max().item(), 10, device='cuda')
        if arm == 'Cox-Time':
            self.cases = self.train[event[self.train]]
            self.at_risk = (time[self.train] >= time[self.cases, None]).float()

    def epoch(self):
        self.model.train()
        source = torch.arange(len(self.cases), device='cuda') if self.arm == 'Cox-Time' else self.train
        for idx in batch_indices(source):
            if self.arm == 'Cox-Time':
                case = self.cases[idx]
                control = self.train[torch.multinomial(self.at_risk[idx], 1).flatten()]
                time = ((self.time[case] - self.days_mean) / self.days_scale).unsqueeze(1)
                case_score = self.model(torch.cat((self.x[case], time), 1))
                control_score = self.model(torch.cat((self.x[control], time), 1))
                loss = F.softplus(control_score - case_score).mean()
            elif self.arm == 'PC-Hazard':
                t = self.time[idx]
                interval = torch.searchsorted(self.cuts[1:], t).clamp_max(8)
                fraction = (t - self.cuts[interval]) / (self.cuts[interval + 1] - self.cuts[interval])
                logits = self.model(self.x[idx])
                hazard = F.softplus(logits)
                h_now = hazard.gather(1, interval[:, None]).ravel()
                past = (hazard * (torch.arange(9, device='cuda') < interval[:, None])).sum(dim=1)
                loss = (past + fraction * h_now - self.event[idx] * h_now.clamp_min(1e-20).log()).mean()
            else:
                loss = cox_loss(self.model(self.x[idx]), self.time[idx], self.event[idx])
            if not loss.isfinite():
                raise FloatingPointError('Nonfinite survival loss')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

    @torch.inference_mode()
    def predict(self, idx):
        self.model.eval()
        x = self.x[idx]
        if self.arm in WIDTHS:
            risk = self.model(x).cpu().numpy()
            return np.column_stack([risk] * 3)
        months = torch.arange(1, 61, device='cuda')
        if self.arm == 'PC-Hazard':
            fraction = ((months[:, None] - self.cuts[:-1]) / self.cuts.diff()).clamp(0, 1)
            cumulative = fraction @ F.softplus(self.model(x)).T
        else:
            times = self.time[self.train]
            grid, counts = times[self.event[self.train]].unique(sorted=True, return_counts=True)
            scaled = (grid - self.days_mean) / self.days_scale
            fitting = cox_time_matrix(self.model, self.x[self.train], scaled)
            denominator = fitting.masked_fill(times < grid[:, None], -torch.inf).logsumexp(1)
            held = cox_time_matrix(self.model, x, scaled)
            increments = (held - denominator[:, None]).exp() * counts[:, None]
            cumulative = F.pad(increments.cumsum(0), (0, 0, 1, 0))[torch.searchsorted(grid, months, right=True)]
        cdf = -torch.expm1(-cumulative)
        return torch.stack((cdf.mean(0), cdf[35], cdf[59]), dim=1).cpu().numpy()


def run_fold(arm, fold):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cohort, features, _ = inputs()
    fit, stop, train, outer = partition(cohort, fold)
    time = torch.as_tensor(cohort.time.to_numpy(), dtype=torch.float32, device='cuda')
    event = torch.as_tensor(cohort.event.to_numpy(bool), device='cuda')
    x = features.to_numpy()
    out = HERE / 'runs' / arm / f'fold_{fold}'
    if (out / 'completed.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)

    def ci(idx, risk):
        return concordance_index_censored(cohort.event.iloc[idx].to_numpy(bool),
                                          cohort.time.iloc[idx].to_numpy(np.float32), risk)[0]

    inner = FoldFit(arm, x, time, event, fit)
    best, selected = -np.inf, 0
    for epoch in range(1, 31):
        inner.epoch()
        c = ci(stop, inner.predict(stop)[:, 0])
        if c > best:
            best, selected = c, epoch
        if epoch - selected >= 10:
            break
    final = FoldFit(arm, x, time, event, train)
    for _ in range(selected):
        final.epoch()
    train_scores, val_scores = final.predict(train), final.predict(outer)

    def surv(idx):
        return Surv.from_arrays(cohort.event.iloc[idx].to_numpy(bool), cohort.time.iloc[idx].to_numpy(np.float32))

    auc, _ = cumulative_dynamic_auc(surv(train), surv(outer), val_scores[:, 1:], [36., 60.])
    for split, idx, scores in [('train', train, train_scores), ('val', outer, val_scores)]:
        frame = cohort.iloc[idx][['case_id', 'time', 'event']].copy()
        frame[['risk', 'risk_36m', 'risk_60m']] = scores
        frame.to_csv(out / f'{split}_predictions.csv', index=False)
    torch.save(dict(model=final.model.state_dict(), mean=torch.from_numpy(final.scaler.mean_),
                    scale=torch.from_numpy(final.scaler.scale_), grid=final.cuts.cpu(),
                    time_mean=final.days_mean.cpu(), time_scale=final.days_scale.cpu()), out / 'package.pt')
    row = dict(arm=arm, fold=fold, device='cuda', selected_epoch=selected, stop_cindex=best,
               parameters=sum(param.numel() for param in final.model.parameters()),
               package_mb=(out / 'package.pt').stat().st_size / 1e6, roles=roles_info(cohort, fold),
               train_cindex=ci(train, train_scores[:, 0]), val_cindex=ci(outer, val_scores[:, 0]),
               auc_36m=auc[0], auc_60m=auc[1])
    if not np.isfinite([row[k] for k in METRICS]).all():
        raise FloatingPointError('Nonfinite final metrics')
    dump(out / 'completed.json', row)
    print(arm, fold, row['val_cindex'], flush=True)


def worker(arm, fold):
    directory = HERE / 'logs'
    directory.mkdir(exist_ok=True)
    with (directory / f'{arm}_{fold}.log').open('a') as log:
        subprocess.run([sys.executable, '-u', __file__, '--arm', arm, '--fold', str(fold)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def report():
    import json
    data = pd.DataFrame([json.loads(path.read_text()) for path in sorted(HERE.glob('runs/*/fold_*/completed.json'))])
    if len(data) != 35 or set(data.arm) != set(ARMS):
        raise ValueError('Incomplete Radiomics comparison')
    for _, group in data.groupby('fold'):
        assert len({role['roles_sha256'] for role in group.roles}) == 1
    data.drop(columns='roles').to_csv(HERE / 'fold_metrics.csv', index=False)
    data.groupby('arm')[METRICS + ['parameters', 'package_mb']].agg(['mean', 'std']).to_csv(HERE / 'summary.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--fold', type=int, choices=range(5))
    args = parser.parse_args()
    if args.arm:
        run_fold(args.arm, args.fold)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda job: worker(*job), [(a, f) for a in ARMS for f in range(5)]))
        report()
