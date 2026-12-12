"""Complete the matched v8 CT baseline table by refitting four archived models."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored
import torch

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
ROOT = THESIS.parent
COMPARISON = THESIS / '第三章对比实验/Comparison_V2/03_CT生存模型对比'
ARCHIVE = COMPARISON / '扩展对比'
sys.path.insert(0, str(ROOT / 'tests/77_teacher_seed_ensemble'))
from protocol import dump, partition, roles_info

sys.path.insert(0, str(ARCHIVE))
spec = importlib.util.spec_from_file_location('archived_ct_models', ARCHIVE / 'run.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
sys.path.remove(str(ARCHIVE))

ARMS = ('DeepHit', *previous.IMAGE)
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


def run_fold(arm, fold):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cohort, features, cfg = previous.v1.inputs()
    fit, stop, train, val = partition(cohort, fold)
    out = HERE / 'runs' / arm / f'fold_{fold}'
    if (out / 'completed.json').is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    tabular = arm == 'DeepHit'
    time = torch.as_tensor(cohort.time.to_numpy(), dtype=torch.float32, device='cuda')
    event = torch.as_tensor(cohort.event.to_numpy(bool), device='cuda')
    raw = features.to_numpy() if tabular else previous.roi_inputs(cohort, cfg)
    use_amp = not tabular and torch.cuda.is_bf16_supported()
    best, selected = -np.inf, 0

    @torch.inference_mode()
    def predict(indices):
        model.eval()
        return torch.cat([previous.scores(arm, model, batch, grid) for batch in
                          data[indices].split(32 if tabular else previous.MICRO_BATCH)])

    print(f'{arm} fold {fold}, {torch.cuda.get_device_name()}, BF16={use_amp}', flush=True)
    for phase, idx in [('inner', fit), ('outer', train)]:
        previous.seed_everything(123)
        generator = torch.Generator(device='cuda').manual_seed(123)
        model = previous.build_model(arm, pretrained=True).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
        indices = torch.as_tensor(idx, device='cuda')
        grid = previous.duration_grid(arm, time[indices]) if tabular else None
        if tabular:
            scaler = StandardScaler().fit(raw[idx])
            data = torch.as_tensor(scaler.transform(raw), dtype=torch.float32, device='cuda')
        else:
            data = raw
        for epoch in range(1, (30 if phase == 'inner' else selected) + 1):
            model.train()
            for batch in previous.batches(len(idx), 32, generator):
                selected_idx = indices[batch]
                x = data[selected_idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                    output = model(x) if tabular else torch.cat([model(v) for v in x.split(previous.MICRO_BATCH)])
                args = (output.float(), time[selected_idx], event[selected_idx])
                loss = previous.deephit_loss(*args, grid) if tabular else previous.cox_loss(*args)
                if not loss.isfinite():
                    raise FloatingPointError(f'Nonfinite loss in {arm} fold {fold}, {phase} {epoch}')
                loss.backward()
                optimizer.step()
            if phase == 'inner':
                score = concordance_index_censored(event[stop].cpu().numpy(), time[stop].cpu().numpy(),
                                                    predict(stop)[:, 0].cpu().numpy())[0]
                if score > best:
                    best, selected = score, epoch
                print(f'inner {epoch}: STOP C-index {score:.6f}', flush=True)
                if epoch - selected >= 10:
                    break
            else:
                print(f'outer refit {epoch}/{selected}', flush=True)

    weights = out / 'weights.pt'
    torch.save(model.state_dict(), weights)
    preprocess = 0
    if tabular:
        f = out / 'preprocess.pt'
        torch.save(dict(mean=torch.from_numpy(scaler.mean_), scale=torch.from_numpy(scaler.scale_), grid=grid.cpu()), f)
        preprocess = f.stat().st_size
    train_risk, val_risk = predict(train), predict(val)
    measured = previous.evaluate((time[train], event[train], time[val], event[val]), train_risk, val_risk)
    for split, idx, risk in [('train', train, train_risk), ('val', val, val_risk)]:
        frame = cohort.iloc[idx][['ct_id', 'time', 'event']].copy()
        frame[['risk_score', 'risk_36m', 'risk_60m']] = risk.cpu().numpy()
        frame.to_csv(out / f'{split}_predictions.csv', index=False)
    dump(out / 'completed.json', dict(
        model=arm, fold=fold, selected_epoch=selected, stop_cindex=best, device='cuda',
        gpu=torch.cuda.get_device_name(), training_bf16=use_amp, roles=roles_info(cohort, fold),
        complexity_unit='parameters', complexity_count=sum(p.numel() for p in model.parameters()),
        weight_mb=weights.stat().st_size / 1e6, package_mb=(weights.stat().st_size + preprocess) / 1e6,
        **{k: measured[k] for k in METRICS},
    ))


def worker(arm, fold):
    directory = HERE / 'logs'
    directory.mkdir(exist_ok=True)
    with (directory / f'{arm}_{fold}.log').open('a') as log:
        subprocess.run([sys.executable, '-u', __file__, '--arm', arm, '--fold', str(fold)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def report():
    from summarize import summarize

    summarize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument('--arm', choices=ARMS)
    choices.add_argument('--report-only', action='store_true')
    parser.add_argument('--fold', type=int, choices=range(5))
    args = parser.parse_args()
    if args.arm:
        if args.fold is None:
            parser.error('--arm requires --fold')
        run_fold(args.arm, args.fold)
    elif args.report_only:
        report()
    else:
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda job: worker(*job), [(arm, fold) for fold in range(5) for arm in ARMS]))
        report()
