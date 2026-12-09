"""Distill frozen Test65 pre-attention CT features into a fresh DeepSurv."""
import argparse
import importlib.util
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
import torch
from torch import nn
from torch.nn import functional as F
import yaml

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
ROOT = THESIS.parent
sys.path.insert(0, str(ROOT))
from cox_utils import evaluate_survival
from dataset import RadiomicsDataset, build_dataloader, load_radiomics_cohort, load_radiomics_features
from loss import survival_loss
from model.radiomics import DeepSurv
from utils import seed_everything

TEACHER = THESIS / '03_病理CT教师'
FOLDS = range(5)
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']
DEVICE = torch.device('cuda')
SEED, DROPOUT, BATCH, EPOCHS, PATIENCE = 123, .25, 32, 30, 10
LR, WEIGHT_DECAY, GRAD_FRACTION = 1e-4, 5e-4, .1


def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def inputs():
    from hashlib import sha256
    cfg = yaml.safe_load((TEACHER / '结果/run_config.yaml').read_text())
    assert (cfg['source_arm'], cfg['alignment_topk'], cfg['alignment_weight']) == ('k4_w0.1', 4, .1)
    for key, name in [('cohort', 'cohort_csv'), ('feature', 'feature_file')]:
        assert sha256(Path(cfg[name]).read_bytes()).hexdigest() == cfg[f'{key}_sha256']
    cohort = load_radiomics_cohort(cfg['cohort_csv'])
    features = load_radiomics_features(cfg['feature_file'], cohort)
    assert features.shape == (721, 413) and cohort.event.sum() == 251
    assert not cohort.case_id.duplicated().any() and set(cohort.split) == set(FOLDS)
    return cohort, features


def loaders(cohort, features, fold):
    tr = np.flatnonzero(cohort.split.ne(fold))
    va = np.flatnonzero(cohort.split.eq(fold))
    data = RadiomicsDataset(cohort, features, tr)
    train = build_dataloader(data, tr, batch_size=BATCH, shuffle=True, merge_tail=True, num_workers=0)
    train_eval = build_dataloader(data, tr, batch_size=BATCH, num_workers=0)
    val = build_dataloader(data, va, batch_size=BATCH, num_workers=0)
    return data, train, train_eval, val


def teacher_targets(cohort, features, data, fold):
    source = ROOT / 'tests/65_token_concat_max_pamt/models.py'
    spec = importlib.util.spec_from_file_location('test65_feature_teacher', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checkpoint = TEACHER / '模型与配置' / f'fold_{fold}'
    cfg = yaml.safe_load((checkpoint / 'model_config.yaml').read_text())
    teacher = module.TokenConcatMaxPAMT(**cfg).to(DEVICE).eval().requires_grad_(False)
    teacher.load_state_dict(torch.load(checkpoint / 'best_model.pth', map_location=DEVICE, weights_only=True))
    idx = np.flatnonzero(cohort.split.ne(fold))
    x = joblib.load(checkpoint / 'preprocessor.joblib').transform(features.iloc[idx]).astype(np.float32)
    np.testing.assert_array_equal(x, data.features[idx].numpy())
    case_ids = cohort.case_id.iloc[idx].to_numpy(dtype=str)
    predictions = pd.read_csv(TEACHER / '结果' / f'fold_{fold}/train_predictions.csv', dtype={'case_id': str})
    assert predictions.case_id.is_unique and set(case_ids) == set(predictions.case_id)
    pooled, kappas = [], []
    with torch.no_grad():
        for ct in torch.from_numpy(x).split(BATCH):
            ct = ct.to(DEVICE)
            tokens = torch.stack([encoder(ct[:, indices]) for encoder, indices in
                                  zip(teacher.ct_encoders, teacher.feature_groups.values())], dim=1)
            assert tokens.shape[1:] == (7, 256)
            normalized = F.layer_norm(tokens, (256,))
            target = normalized.mean(dim=1)
            strength = normalized.norm(dim=-1).mean(dim=1)
            kappa = target.norm(dim=-1) / strength.clamp_min(1e-8)
            pooled.append(target.cpu().numpy())
            kappas.append(kappa.cpu().numpy())
    pooled, kappa = np.concatenate(pooled), np.concatenate(kappas)
    assert np.all(np.linalg.norm(pooled, axis=1) > 1e-8) and np.max(kappa) <= 1 + 1e-6
    path = HERE / 'targets' / f'fold_{fold}.npz'
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, case_ids=case_ids, features=pooled, kappa=kappa)
    return dict(fold=fold, patients=len(case_ids), mean=float(kappa.mean()), minimum=float(kappa.min()),
                p05=float(np.quantile(kappa, .05)), median=float(np.median(kappa)),
                p95=float(np.quantile(kappa, .95)), fraction_lt_0_2=float(np.mean(kappa < .2)))


def load_targets(cohort, fold):
    with np.load(HERE / 'targets' / f'fold_{fold}.npz', allow_pickle=False) as saved:
        case_ids = saved['case_ids']
        expected = cohort.case_id[cohort.split.ne(fold)]
        assert len(case_ids) == len(set(case_ids)) and set(case_ids) == set(expected)
        target = torch.from_numpy(saved['features']).to(DEVICE)
    assert target.shape == (len(expected), 256) and torch.isfinite(target).all()
    return target, {name: i for i, name in enumerate(case_ids)}


def fresh_models():
    seed_everything(SEED)
    student = DeepSurv(413, dropout=DROPOUT).to(DEVICE)
    with torch.random.fork_rng(devices=[]):
        projector = nn.Linear(64, 256)
    return student, projector.to(DEVICE)


def loss_parts(student, projector, target, lookup, batch):
    ct, event, time, ids = batch
    hidden = student.risk_head[:-1](ct.to(DEVICE))
    risk = student.risk_head[-1](hidden).flatten()
    projected = projector(hidden)
    reference = target[[lookup[name] for name in ids]]
    cox = survival_loss(risk, time.to(DEVICE), event.to(DEVICE), 'cox')
    feature = (1 - F.cosine_similarity(projected, reference, dim=1, eps=1e-8)).mean()
    return cox, feature


def gradient_norm(loss, shared):
    grads = torch.autograd.grad(loss, shared, retain_graph=True)
    return float(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])))


def prepare(cohort, features):
    kappas, calibration = [], []
    for fold in FOLDS:
        data, train, _, _ = loaders(cohort, features, fold)
        kappas.append(teacher_targets(cohort, features, data, fold))
        target, lookup = load_targets(cohort, fold)
        student, projector = fresh_models()
        shared = tuple(student.risk_head[:-1].parameters())
        for number, batch in enumerate(islice(train, 10), 1):
            cox, feature = loss_parts(student, projector, target, lookup, batch)
            calibration.append(dict(fold=fold, batch=number, cox=cox.item(), feature=feature.item(),
                                    cox_grad=gradient_norm(cox, shared), feature_grad=gradient_norm(feature, shared)))
    table = pd.DataFrame(calibration)
    assert len(table) == 50 and np.isfinite(table.select_dtypes('number')).all().all()
    assert table.feature_grad.mean() > 0 and table.cox_grad.mean() > 0
    weight = GRAD_FRACTION * table.cox_grad.mean() / (table.feature_grad.mean() + 1e-8)
    table.assign(weighted_feature_grad=weight * table.feature_grad).to_csv(HERE / 'gradient_calibration.csv', index=False)
    pd.DataFrame(kappas).to_csv(HERE / 'token_cancellation.csv', index=False)
    dump(HERE / 'protocol.json', dict(teacher='Test65 k4_w0.1', seed=SEED, lr=LR, weight_decay=WEIGHT_DECAY,
         dropout=DROPOUT, batch_size=BATCH, num_epochs=EPOCHS, patience=PATIENCE,
         lambda_feature=float(weight), calibration='0.1 * ratio of pooled mean shared gradient norms, first 10 training batches per fold, no updates',
         validation='Outer Val C-index selects first best checkpoint; exploratory'))
    print('CALIBRATED', weight, flush=True)


def validation_score(student, loader):
    student.eval()
    risk, time, event = [], [], []
    with torch.no_grad():
        for ct, e, t, _ in loader:
            risk.extend(student(ct.to(DEVICE)).cpu().numpy())
            time.extend(t.numpy())
            event.extend(e.numpy())
    return float(concordance_index_censored(np.asarray(event, bool), np.asarray(time), np.asarray(risk))[0])


def train_fold(cohort, features, fold):
    data, train, train_eval, val = loaders(cohort, features, fold)
    target, lookup = load_targets(cohort, fold)
    weight = json.loads((HERE / 'protocol.json').read_text())['lambda_feature']
    student, projector = fresh_models()
    shared = tuple(student.risk_head[:-1].parameters())
    optimizer = torch.optim.Adam([*student.parameters(), *projector.parameters()], lr=LR, weight_decay=WEIGHT_DECAY)
    out, checkpoint = (HERE / kind / f'fold_{fold}' for kind in ('results', 'checkpoints'))
    out.mkdir(parents=True)
    checkpoint.mkdir(parents=True)
    joblib.dump(data.preprocessor, checkpoint / 'preprocessor.joblib')
    best, selected, curves = -np.inf, 0, []
    for epoch in range(1, EPOCHS + 1):
        student.train()
        projector.train()
        parts = []
        for batch in train:
            cox, feature = loss_parts(student, projector, target, lookup, batch)
            total = cox + weight * feature
            if not torch.isfinite(total):
                raise FloatingPointError(f'Nonfinite loss in fold {fold}')
            parts.append([cox.item(), feature.item(), total.item(), gradient_norm(cox, shared),
                          gradient_norm(feature, shared)])
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
        score = validation_score(student, val)
        row = dict(zip(('cox', 'feature', 'total', 'cox_grad', 'feature_grad'), np.mean(parts, axis=0)))
        row.update(fold=fold, epoch=epoch, val_cindex=score, weighted_feature_grad=weight * row['feature_grad'])
        curves.append(row)
        pd.DataFrame(curves).to_csv(out / 'epochs.csv', index=False)
        print(row, flush=True)
        if score > best:
            best, selected = score, epoch
            torch.save(student.state_dict(), checkpoint / 'best_model.pth')
        if epoch - selected >= PATIENCE:
            break
    student.load_state_dict(torch.load(checkpoint / 'best_model.pth', map_location=DEVICE, weights_only=True))
    metrics = evaluate_survival(student, train_eval, val, DEVICE, save_dir=out)
    assert abs(metrics['val_cindex'] - best) < 1e-12
    base = sum(p.numel() for p in student.parameters())
    aux = sum(p.numel() for p in projector.parameters())
    assert (base, aux) == (61313, 16640)
    dump(out / 'metrics.json', dict(fold=fold, selected_epoch=selected, inference_parameters=base,
         auxiliary_parameters=aux, training_parameters=base + aux, **{key: metrics[key] for key in METRICS}))
    print('COMPLETE', fold, flush=True)


def summarize(cohort):
    rows, curves = [], []
    for fold in FOLDS:
        out = HERE / 'results' / f'fold_{fold}'
        row = json.loads((out / 'metrics.json').read_text())
        arrays = {}
        for split, mask in [('train', cohort.split.ne(fold)), ('val', cohort.split.eq(fold))]:
            df = pd.read_csv(out / f'{split}_predictions.csv', dtype={'case_id': str}).set_index('case_id', verify_integrity=True)
            expected = cohort.loc[mask].set_index('case_id')
            assert set(df.index) == set(expected.index)
            event, time, risk = df['dfs.status'].to_numpy(bool), df['dfs.month'].to_numpy(np.float32), df.risk_score.to_numpy()
            expected = expected.loc[df.index]
            np.testing.assert_array_equal(event, expected.event.to_numpy(bool))
            np.testing.assert_array_equal(time, expected.time.to_numpy(np.float32))
            np.testing.assert_allclose(concordance_index_censored(event, time, risk)[0], row[f'{split}_cindex'], atol=1e-9, rtol=0)
            arrays[split] = Surv.from_arrays(event, time), risk
        for month in (36, 60):
            value = cumulative_dynamic_auc(arrays['train'][0], *arrays['val'], [month])[0][0]
            np.testing.assert_allclose(value, row[f'auc_{month}m'], atol=1e-9, rtol=0)
        rows.append(row)
        curves.append(pd.read_csv(out / 'epochs.csv'))
    folds = pd.DataFrame(rows)
    folds.to_csv(HERE / 'fold_metrics.csv', index=False)
    pd.concat(curves, ignore_index=True).to_csv(HERE / 'training_curves.csv', index=False)
    baseline = pd.read_csv(THESIS / '02_单模态CT/结果/metrics.csv', dtype={'fold': str}).set_index('fold')
    mse = pd.read_csv(THESIS / 'Test65风险尺度匹配/summary.csv', index_col='model').loc['MSE Test65 matched']
    mse_folds = pd.read_csv(THESIS / 'Test65风险尺度匹配/fold_metrics.csv')
    mse_folds = mse_folds[mse_folds.model.eq('MSE Test65 matched')].set_index('fold')
    result = pd.DataFrame([baseline.loc['mean', METRICS].astype(float), mse[METRICS], folds[METRICS].mean()],
                          index=['A CT only', 'B matched-risk MSE', 'C CT Feature KD'])
    result.to_csv(HERE / 'summary.csv', index_label='model')
    fold_comparison = folds.set_index('fold')[['val_cindex']].rename(columns={'val_cindex': 'C'})
    fold_comparison['A'] = baseline.loc[list(map(str, FOLDS)), 'val_cindex'].to_numpy(float)
    fold_comparison['B'] = mse_folds.val_cindex
    cfg = json.loads((HERE / 'protocol.json').read_text())
    kappas = pd.read_csv(HERE / 'token_cancellation.csv')
    (HERE / 'report.md').write_text('# Test65 患者级 CT 特征蒸馏\n\n'
        f"按五折训练批次初始共享梯度均值估计统一权重 **{cfg['lambda_feature']:.6f}**。"
        '各折教师仅为本折训练患者提取 CT Token。学生从头训练，参数量为 61,313，训练期辅助投影头额外 16,640。'
        '按外层验证 C-index 选轮，跨折统一权重与外层选轮使结果属于探索性比较。\n\n'
        + result.to_markdown(floatfmt='.4f') + '\n\n'
        + fold_comparison[['A', 'B', 'C']].to_markdown(floatfmt='.4f') + '\n\n'
        + kappas.to_markdown(index=False, floatfmt='.4f') + '\n')
    dump(HERE / 'verification.json', dict(folds=5, prediction_files=10, metrics_recomputed=True))
    print(result.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('launch', 'supervise', 'fold', 'summarize'))
    parser.add_argument('--fold', type=int, choices=FOLDS)
    args = parser.parse_args()
    if args.task != 'summarize' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    logs = HERE / 'logs'
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    if args.task == 'launch':
        logs.mkdir(exist_ok=True)
        with (HERE / 'launch.lock').open('x') as lock:
            lock.write('Feature KD\n')
        with (logs / 'supervisor.log').open('w') as log:
            job = subprocess.Popen([sys.executable, '-u', __file__, 'supervise'], env=env, stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        print('CUDA supervisor', job.pid, flush=True)
        return
    cohort, features = inputs()
    if args.task == 'fold':
        if args.fold is None:
            parser.error('fold requires --fold')
        train_fold(cohort, features, args.fold)
    elif args.task == 'summarize':
        summarize(cohort)
    else:
        prepare(cohort, features)
        jobs = []
        for fold in FOLDS:
            with (logs / f'fold_{fold}.log').open('w') as log:
                jobs.append(subprocess.Popen([sys.executable, '-u', __file__, 'fold', '--fold', str(fold)],
                                             env=env, stdout=log, stderr=subprocess.STDOUT))
        codes = [job.wait() for job in jobs]
        if any(codes):
            raise RuntimeError(f'Fold worker exit codes: {codes}')
        summarize(cohort)


if __name__ == '__main__':
    main()
