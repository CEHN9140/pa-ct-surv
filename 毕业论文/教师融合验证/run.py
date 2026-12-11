"""Inner-selected, outer-refitted v8 teacher comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from sksurv.metrics import concordance_index_censored

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tests/77_teacher_seed_ensemble'))
from protocol import dump, inputs, partition, roles_info

from cox_utils import evaluate_survival
from dataset import RadiomicsPaDataset, build_dataloader, cox_batch_sizes
from loss import cox_loss
from utils import seed_everything

spec = importlib.util.spec_from_file_location('test58_models', ROOT / 'tests/58_teacher_information_path/models.py')
matched = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matched)
ARMS = ('B', 'C', 'D', 'Gated')
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


class GatedTeacher(matched.MatchedTeacher):
    def __init__(self, **model_config):
        super().__init__(variant='C', **model_config)
        self.gate_logit = torch.nn.Parameter(torch.tensor(math.log(0.2 / 0.8)))
        self.coattn.register_forward_hook(self.residual)

    def residual(self, mha, inputs, output):
        attended, weights = output
        uniform = matched.value_readout(mha, inputs[2]).mean(dim=1, keepdim=True)
        return torch.lerp(uniform, attended, self.gate_logit.sigmoid()), weights


def load_batches(data, indices, train=False):
    return build_dataloader(data, indices, batch_size=1 if train else 32, shuffle=train,
                            num_workers=0, pin_memory=train)


def fit_epoch(model, loader, optimizer, align):
    model.train()
    endpoints = set(np.cumsum(cox_batch_sizes(len(loader), 32)))
    risks, times, events, alignment = [], [], [], []
    for index, (ct, pa, event, time, _) in enumerate(loader, 1):
        out = model(ct.cuda(), pa.cuda())
        risks.append(out[0])
        times.append(time.cuda())
        events.append(event.cuda())
        if align:
            alignment.append(out[-1])
        if index in endpoints:
            loss = cox_loss(torch.cat(risks), torch.cat(times), torch.cat(events))
            if align:
                loss = loss + 10 * torch.stack(alignment).mean()
            if not loss.isfinite():
                raise FloatingPointError('Nonfinite teacher loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            risks.clear()
            times.clear()
            events.clear()
            alignment.clear()


@torch.inference_mode()
def inner_score(model, data, held):
    model.eval()
    risk, events, times = [], [], []
    for ct, pa, event, time, _ in load_batches(data, held):
        risk.extend(model(ct.cuda(), pa.cuda())[0].cpu().tolist())
        times.extend(time.tolist())
        events.extend(event.tolist())
    return concordance_index_censored(np.asarray(events, dtype=bool), times, risk)[0]


def run_fold(arm, fold):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cohort, features, groups = inputs()
    fit, stop, train, outer = partition(cohort, fold)
    out = HERE / 'runs' / arm / f'fold_{fold}'
    if (out / 'completed.json').is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    model_config = dict(input_dim=413, feature_groups=groups, dropout=.25, pa_model='abmil')
    best, selected = -np.inf, 0
    initial_digest = None
    for phase, indices in [('inner', fit), ('outer', train)]:
        data = RadiomicsPaDataset(cohort, features, indices)
        seed_everything(123)
        model = (GatedTeacher(**model_config) if arm == 'Gated' else
                 matched.MatchedTeacher(variant=arm, **model_config)).cuda()
        digest = sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
        loader = load_batches(data, indices, train=True)
        if phase == 'inner':
            initial_digest = digest
            for epoch in range(1, 31):
                fit_epoch(model, loader, opt, arm == 'D')
                score = inner_score(model, data, stop)
                if score > best:
                    best, selected = score, epoch
                print(arm, fold, phase, epoch, f'STOP C={score:.6f}', flush=True)
                if epoch - selected >= 10:
                    break
        else:
            if digest != initial_digest:
                raise RuntimeError('Outer model must restart from matching fresh initialization')
            for epoch in range(1, selected + 1):
                fit_epoch(model, loader, opt, arm == 'D')
                print(arm, fold, phase, epoch, flush=True)
    torch.save(model.state_dict(), out / 'best_model.pth')
    metrics = evaluate_survival(model, load_batches(data, train), load_batches(data, outer),
                                torch.device('cuda'), save_dir=out)
    keep = {key: metrics[key] for key in METRICS}
    if not np.isfinite(list(keep.values())).all():
        raise FloatingPointError('Nonfinite final metrics')
    gate = float(model.gate_logit.detach().sigmoid()) if arm == 'Gated' else None
    dump(out / 'completed.json', dict(arm=arm, fold=fold, device='cuda', selected_epoch=selected,
                                     stop_cindex=best, gate=gate, roles=roles_info(cohort, fold), **keep))


def historical():
    teacher = pd.read_csv(ROOT / 'tests/58_teacher_information_path/fold_metrics.csv')
    student = pd.read_csv(HERE.parent / '第三章消融实验/教师来源对比/fold_metrics.csv')
    metrics = ['val_cindex', 'auc_36m', 'auc_60m']
    rows = []
    for level in ('teacher', 'student'):
        data = (teacher.rename(columns={'variant': 'arm'})[['arm', 'fold', *metrics]] if level == 'teacher'
                else student.rename(columns={'teacher': 'arm', **{f'student_{m}': m for m in metrics}})
                [['arm', 'fold', *metrics]])
        pivot = data.query('arm in @ARMS').pivot(index='fold', columns='arm')
        for first, second in [('C', 'B'), ('D', 'C'), ('D', 'B')]:
            for metric in metrics:
                diff = pivot[metric][first] - pivot[metric][second]
                rows.append(dict(level=level, contrast=f'{first}-{second}', metric=metric,
                                 **{f'fold_{f}': val for f, val in diff.items()},
                                 mean_delta=diff.mean(), wins=int(diff.gt(0).sum())))
    pd.DataFrame(rows).to_csv(HERE / 'historical_paired.csv', index=False)


def summarize():
    rows = [json.loads(p.read_text()) for p in sorted(HERE.glob('runs/*/fold_*/completed.json'))]
    data = pd.DataFrame(rows)
    if len(rows) != 20 or any(set(group.fold) != set(range(5)) for _, group in data.groupby('arm')):
        raise ValueError('Expected four complete five-fold arms')
    for _, group in data.groupby('fold'):
        assert len({role['roles_sha256'] for role in group.roles}) == 1
    data.drop(columns='roles').to_csv(HERE / 'fold_metrics.csv', index=False)
    data.groupby('arm')[METRICS + ['gate']].agg(['mean', 'std']).to_csv(HERE / 'summary.csv')
    pivot = data.pivot(index='fold', columns='arm')
    rows = []
    for base in ARMS[:-1]:
        for metric in METRICS[1:]:
            delta = pivot[metric]['Gated'] - pivot[metric][base]
            rows.append(dict(reference=base, metric=metric, **{f'fold_{f}': x for f, x in delta.items()},
                             mean_delta=delta.mean(), wins=int(delta.gt(0).sum())))
    pd.DataFrame(rows).to_csv(HERE / 'paired.csv', index=False)


def worker(arm, fold):
    out = HERE / 'logs'
    out.mkdir(exist_ok=True)
    with (out / f'{arm}_{fold}.log').open('a') as log:
        subprocess.run([sys.executable, '-u', __file__, '--arm', arm, '--fold', str(fold)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--historical', action='store_true')
    args = parser.parse_args()
    if args.historical:
        historical()
    elif args.arm:
        run_fold(args.arm, args.fold)
    else:
        historical()
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda job: worker(*job), [(arm, fold) for arm in ARMS for fold in range(5)]))
        summarize()
