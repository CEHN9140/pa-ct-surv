"""GPU-only supplement for thesis CT survival comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from run import bench, censoring_survival, correct, cv, metrics, v1

from dataset import load_ct_npy
from loss import cox_loss
from model.resnet_cox import ResNetCox
from models import deephit_loss, duration_grid, image_model, nnet_loss, risk_scores, tabular_model
from utils import seed_everything

TABULAR = ('Nnet-survival', 'DeepHit')
RESNET = '3D ResNet-18 + Cox'
IMAGE = (RESNET, '3D DenseNet-121 + Cox', '3D MobileNetV2 + Cox')
STUDENT = 'DeepSurv-style CT Student + Listwise KD'
MODELS = TABULAR + IMAGE
GROUPS = (
    ('传统 Radiomics', ('Elastic-Net Cox', 'RSF', 'GBSA')),
    ('轻量深度 Radiomics', ('DeepSurv', *TABULAR, STUDENT)),
    ('三维 CT 影像', (*IMAGE, STUDENT)),
)
MICRO_BATCH = 4


def roi_inputs(cohort, config):
    source = pd.read_csv(config['cohort_csv'], dtype={'ct_id': str}).set_index('ct_id', verify_integrity=True)
    paths = source.loc[cohort.ct_id, 'ct_path']
    return torch.from_numpy(np.stack([load_ct_npy(path, 64) for path in paths])).cuda()


def build_model(name, pretrained=False):
    if name in TABULAR:
        return tabular_model(name)
    if name == RESNET:
        weight = v1.ROOT / 'model/ct_pretrain/resnet_18_23dataset.pth'
        model = ResNetCox(model_depth=18, pretrained_path=str(weight) if pretrained else None)
        model.fc = torch.nn.Linear(model.fc[0].in_features, 1)
        return model
    return image_model(name)


def scores(name, model, inputs, grid):
    prediction = model(inputs).float()
    if name in TABULAR:
        return risk_scores(name, prediction, grid)
    return prediction.reshape(-1, 1).expand(-1, 3)


def evaluate(targets, train, val):
    report = metrics(*targets, train[:, 0], val[:, 0])
    for col, horizon in enumerate((36, 60), 1):
        time, event, val_time, val_event = targets
        case = val_event & (val_time <= horizon)
        control = val_time > horizon

        weight = censoring_survival(time, event, val_time[case]).reciprocal()
        ordered = correct(val[case, col, None] - val[control, col][None])
        auc = (ordered.mean(1) * weight).sum() / weight.sum()
        if not auc.isfinite():
            raise FloatingPointError('Nonfinite time-dependent AUC')
        report[f'auc_{horizon}m'] = auc.item()
    return report


def batches(size, batch_size, generator):
    chunks = list(torch.randperm(size, generator=generator, device='cuda').split(batch_size))
    if len(chunks[-1]) < batch_size and len(chunks) > 1:
        chunks[-2] = torch.cat(chunks[-2:])
        chunks.pop()
    return chunks


def fit(name, fold):
    cohort, features, cfg = v1.inputs()
    tr, va, *targets = cv(cohort, fold)
    train_time, train_event, _, _ = targets
    config = v1.yaml.safe_load((v1.THESIS / v1.CORE[1] / '结果/run_config.yaml').read_text())
    seed = config['seed']
    seed_everything(seed)
    generator = torch.Generator(device='cuda').manual_seed(seed)
    tabular = name in TABULAR
    model = build_model(name, pretrained=True).cuda()
    scaler_state = {}
    grid = duration_grid(name, train_time) if tabular else None
    train_idx = torch.as_tensor(tr, device='cuda')
    if tabular:
        scaler = StandardScaler().fit(features.iloc[tr])
        data = torch.from_numpy(scaler.transform(features).astype('float32')).cuda()
        scaler_state = dict(mean=torch.from_numpy(scaler.mean_), scale=torch.from_numpy(scaler.scale_), grid=grid.cpu())
        raw = torch.as_tensor(features.to_numpy(), dtype=torch.float64, device='cuda')
        loss_fn = nnet_loss if name == 'Nnet-survival' else deephit_loss
    else:
        data = roi_inputs(cohort, cfg)
        raw = data
        loss_fn = cox_loss

    out = HERE / 'runs' / name / f'fold_{fold}'
    out.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    batch_size = config['batch_size']
    best_epoch, best_score = 0, -1.0
    use_amp = not tabular and torch.cuda.is_bf16_supported()
    print(f'{name} fold={fold} GPU={torch.cuda.get_device_name()} bf16={use_amp}', flush=True)
    history = []
    for epoch in range(1, config['num_epochs'] + 1):
        model.train()
        losses = []
        for batch in batches(len(tr), batch_size, generator):
            optimizer.zero_grad(set_to_none=True)
            inputs = data[train_idx[batch]]
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                if tabular:
                    prediction = model(inputs)
                else:
                    prediction = torch.cat([model(chunk) for chunk in inputs.split(MICRO_BATCH)])
            loss_args = (prediction.float(), train_time[batch], train_event[batch])
            loss = loss_fn(*loss_args, grid) if tabular else loss_fn(*loss_args)
            if not loss.isfinite():
                raise FloatingPointError(f'{name} fold {fold} epoch {epoch}')
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())

        model.eval()
        with torch.inference_mode():
            train_risk, val_risk = (
                torch.cat([scores(name, model, chunk, grid) for chunk in data[idx].split(16 if tabular else MICRO_BATCH)])
                for idx in (tr, va)
            )
            report = evaluate(targets, train_risk, val_risk)
        history.append(dict(epoch=epoch, loss=torch.stack(losses).mean().item(), **report))
        print(f'epoch={epoch} val_cindex={report["val_cindex"]:.6f}', flush=True)
        if report['val_cindex'] > best_score:
            best_epoch, best_score = epoch, report['val_cindex']
            best_report = report
            torch.save(model.state_dict(), out / 'weights.pt')
            if scaler_state:
                torch.save(scaler_state, out / 'standardizer.pt')
            for split, indices, risk in (('train', tr, train_risk), ('val', va, val_risk)):
                frame = cohort.iloc[indices][['ct_id', 'time', 'event']].reset_index(drop=True)
                frame[['risk_score', 'risk_36m', 'risk_60m']] = risk.cpu().numpy()
                frame.to_csv(out / f'{split}_predictions.csv', index=False)
        if epoch - best_epoch >= config['patience']:
            break

    model.load_state_dict(torch.load(out / 'weights.pt', weights_only=True))
    model.eval()
    if tabular:
        scaler_state = {key: value.cuda() for key, value in scaler_state.items()}
    with torch.inference_mode():
        def predict(inputs):
            if tabular:
                inputs = ((inputs - scaler_state['mean']) / scaler_state['scale']).float()
            return scores(name, model, inputs, grid)

        for split, idx in (('train', tr), ('val', va)):
            frame = pd.read_csv(out / f'{split}_predictions.csv', dtype={'ct_id':str})
            np.testing.assert_array_equal(frame.ct_id, cohort.iloc[idx].ct_id)
            replay = torch.cat([predict(batch) for batch in raw[idx].split(MICRO_BATCH)])
            np.testing.assert_allclose(replay.cpu(), frame[['risk_score', 'risk_36m', 'risk_60m']],
                                       atol=2e-5, rtol=2e-5)

    pd.DataFrame(history).to_csv(out / 'training_curves.csv', index=False)
    storage = (out / 'weights.pt').stat().st_size
    preprocess = (out / 'standardizer.pt').stat().st_size if tabular else 0
    v1.dump(out / 'completed.json', dict(model=name, fold=fold, best_epoch=best_epoch,
            device='cuda', gpu=torch.cuda.get_device_name(), training_bf16=use_amp,
            complexity_unit='parameters', complexity_count=sum(p.numel() for p in model.parameters()),
            weight_mb=storage / 1e6, package_mb=(storage + preprocess) / 1e6,
            **best_report))


@torch.inference_mode()
def benchmark_images_and_tabular():
    cohort, features, cfg = v1.inputs()
    raw_tabular = torch.as_tensor(features.to_numpy(), dtype=torch.float64, device='cuda')
    raw_images = roi_inputs(cohort, cfg)
    for fold in v1.FOLDS:
        tr, va, *targets = cv(cohort, fold)
        for name in MODELS:
            out = HERE / 'runs' / name / f'fold_{fold}'
            row = json.loads((out / 'completed.json').read_text())
            tabular = name in TABULAR
            model = build_model(name).cuda().eval()
            model.load_state_dict(torch.load(out / 'weights.pt', weights_only=True))
            scaler = torch.load(out / 'standardizer.pt', map_location='cuda', weights_only=True) if tabular else {}

            def predict(inputs):
                if tabular:
                    inputs = ((inputs - scaler['mean']) / scaler['scale']).float()
                return scores(name, model, inputs, scaler.get('grid'))

            inputs = raw_tabular if tabular else raw_images
            row['inference_ms'] = bench(predict, inputs[va[:32]])
            v1.dump(out / 'completed.json', row)


def report():
    existing = pd.read_csv(HERE.parent / 'fold_metrics.csv')
    existing['weight_mb'] = np.nan
    for name, slot in (('DeepSurv', 1), (STUDENT, 3)):
        directory = v1.THESIS / v1.CORE[slot] / '模型与配置'
        for fold in v1.FOLDS:
            weight = directory / f'fold_{fold}/best_model.pth'
            existing.loc[existing.model.eq(name) & existing.fold.eq(fold), 'weight_mb'] = weight.stat().st_size / 1e6
    rows = []
    for group, names in GROUPS:
        for name in names:
            if name in MODELS:
                current = [json.loads(path.read_text()) for path in
                           (HERE / 'runs' / name).glob('fold_*/completed.json')]
                if len(current) != 5 or any('inference_ms' not in row for row in current):
                    continue
                data = pd.DataFrame(current)
            else:
                data = existing[existing.model.eq(name)]
            if set(data.fold) != set(v1.FOLDS) or len(data) != 5:
                raise ValueError(f'Expected five folds for {name}')
            rows.append(data.assign(group=group))
    data = pd.concat(rows, ignore_index=True)
    columns = [*v1.METRICS, 'complexity_count', 'weight_mb', 'package_mb', 'inference_ms']
    data.to_csv(HERE / 'fold_metrics.csv', index=False)
    expected = [(group, name) for group, names in GROUPS for name in names]
    summary = data.groupby(['group', 'model'], sort=False)[columns].mean().reindex(expected)
    summary.to_csv(HERE / 'summary.csv')
    (HERE / 'report.md').write_text(
        '# 实验三扩展对比\n\n空白表示五折结果或统一计时尚未就绪。\n\n' +
        summary.reset_index().to_markdown(index=False, floatfmt='.4f', missingval='—') + '\n'
    )


def train_model(name):
    for fold in v1.FOLDS:
        out = HERE / 'runs' / name / f'fold_{fold}'
        if (out / 'completed.json').exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        with (out / 'train.log').open('a') as log:
            subprocess.run([sys.executable, str(__file__), '--model', name, '--fold', str(fold)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--fold', type=int, choices=v1.FOLDS)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.report:
        report()
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for fitting and benchmarking')
    if args.model is not None:
        if args.fold is None:
            parser.error('--model requires --fold')
        fit(args.model, args.fold)
        return
    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        list(pool.map(train_model, MODELS))
    benchmark_images_and_tabular()
    report()


if __name__ == '__main__':
    main()
