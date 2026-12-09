"""One global-pair KD arm with outer-training-only cross-fitted targets."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
import torch
from torch.nn import functional as F

from diagnose import HERE, THESIS, TOL, comparable

ROOT = THESIS.parent
sys.path.insert(0, str(ROOT))
from cox_utils import evaluate_survival
from ct_train import train_ct
from dataset import (RadiomicsDataset, RadiomicsPaDataset, build_dataloader,
                     load_radiomics_cohort, load_radiomics_features, radiomics_feature_groups)
from loss import survival_loss
from model.radiomics import DeepSurv
from utils import seed_everything
import yaml

DEVICE = torch.device('cuda')
FOLDS = range(5)
SEED, LR, WD, DROPOUT = 123, 1e-4, 5e-4, .25
BATCH, EPOCHS, PATIENCE, KD_WEIGHT, STUDENT_TEMP = 32, 30, 10, 1., 1.
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


def teacher_class():
    spec = importlib.util.spec_from_file_location('test65_pairwise_teacher', ROOT / 'tests/65_token_concat_max_pamt/models.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TokenConcatMaxPAMT


def load_inputs():
    import hashlib
    cfg = yaml.safe_load((THESIS / '03_病理CT教师/结果/run_config.yaml').read_text())
    assert (cfg['source_arm'], cfg['alignment_topk'], cfg['alignment_weight']) == ('k4_w0.1', 4, .1)
    for key, path in [('cohort_sha256', cfg['cohort_csv']), ('feature_sha256', cfg['feature_file'])]:
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == cfg[key]
    c = load_radiomics_cohort(cfg['cohort_csv'])
    x = load_radiomics_features(cfg['feature_file'], c)
    assert x.shape == (721, 413) and c.event.sum() == 251 and c.case_id.is_unique
    return c, x


def loader(data, indices, batch=BATCH, shuffle=False, merge_tail=False):
    return build_dataloader(data, indices, batch_size=batch, shuffle=shuffle,
                            num_workers=0, merge_tail=merge_tail)


def evaluate_risks(model, data_loader):
    model.eval()
    risks, ids = [], []
    with torch.no_grad():
        for batch in data_loader:
            *features, _, _, case_ids = batch
            output = model(*(x.to(DEVICE) for x in features))
            risks.extend((output[0] if isinstance(output, tuple) else output).flatten().cpu().tolist())
            ids.extend(case_ids)
    series = pd.Series(risks, index=ids, dtype=float)
    assert series.index.is_unique and np.isfinite(series).all()
    return series


def train_inner_teacher(model, data, fit, stop, optimizer, checkpoint):
    train = loader(data, fit, shuffle=True, merge_tail=True)
    validation = loader(data, stop)
    patients = data.samples.iloc[stop]
    best, selected = -np.inf, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for ct, pa, event, time, _ in train:
            risk, _, _, pamt = model(ct.to(DEVICE), pa.to(DEVICE))
            loss = survival_loss(risk, time.to(DEVICE), event.to(DEVICE), 'cox') + .1 * pamt
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite inner teacher loss')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        risk = evaluate_risks(model, validation).loc[patients.case_id].to_numpy()
        score = concordance_index_censored(patients.event.to_numpy(bool),
                                          patients.time.to_numpy(np.float32), risk)[0]
        if score > best:
            best, selected = score, epoch
            torch.save(model.state_dict(), checkpoint / 'best_model.pth')
        if epoch - selected >= PATIENCE:
            break
    model.load_state_dict(torch.load(checkpoint / 'best_model.pth', map_location=DEVICE, weights_only=True))
    print('INNER TEACHER STOP', selected, best, flush=True)


def cross_fit(cohort, features, outer, work):
    teacher_impl = teacher_class()
    groups = radiomics_feature_groups(list(features.columns), 'class')
    rows = []
    for held in FOLDS:
        if held == outer:
            continue
        holdout = np.flatnonzero(cohort.split.eq(held))
        eligible = np.flatnonzero(~cohort.split.isin([outer, held]))
        f, s = next(StratifiedShuffleSplit(n_splits=1, test_size=.15, random_state=SEED + held)
                    .split(eligible, cohort.event.iloc[eligible]))
        fit, stop = eligible[f], eligible[s]
        assert not set(fit).intersection(holdout) and not set(stop).intersection(holdout)
        assert not cohort.split.iloc[np.r_[fit, stop, holdout]].eq(outer).any()
        result = work / f'inner_{held}'
        result.mkdir()
        cfg = SimpleNamespace(num_epochs=EPOCHS, patience=PATIENCE, survival_loss='cox',
                              cox_batch_size=BATCH, lambda_ct=0., lambda_pa=0., alignment_weight=.1)
        risks = {}
        for name in ('teacher', 'ct'):
            seed_everything(SEED)
            is_teacher = name == 'teacher'
            data = (RadiomicsPaDataset if is_teacher else RadiomicsDataset)(cohort, features, fit)
            model = (teacher_impl(413, groups, 4, dropout=DROPOUT) if is_teacher else
                     DeepSurv(413, dropout=DROPOUT)).to(DEVICE)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
            checkpoint = result / name
            checkpoint.mkdir()
            print(f'OUTER {outer} INNER {held} {name} fit={len(fit)} stop={len(stop)} holdout={len(holdout)}', flush=True)
            if is_teacher:
                train_inner_teacher(model, data, fit, stop, optimizer, checkpoint)
            else:
                train_ct(model, loader(data, fit, shuffle=True, merge_tail=True), loader(data, stop),
                         optimizer, cfg, DEVICE, held, checkpoint)
            fit_risk = evaluate_risks(model, loader(data, fit))
            hold_risk = evaluate_risks(model, loader(data, holdout))
            sd = fit_risk.std(ddof=0)
            assert np.isfinite(sd) and sd > 0
            risks[name] = (hold_risk - fit_risk.mean()) / sd
        frame = pd.DataFrame(risks).assign(inner=held)
        assert set(frame.index) == set(cohort.case_id.iloc[holdout])
        rows.append(frame)
    out = pd.concat(rows, verify_integrity=True)
    expected = cohort.case_id[cohort.split.ne(outer)]
    assert set(out.index) == set(expected)
    out = out.loc[expected]
    out.to_csv(work / 'cross_fit_risks.csv', index_label='case_id')
    return out


def select_pairs(risks, patients):
    assert risks.index.equals(pd.Index(patients.case_id, name=risks.index.name))
    i, j = comparable(patients.time.to_numpy(np.float32), patients.event.to_numpy(bool))
    t, c = risks.teacher.to_numpy(), risks.ct.to_numpy()
    b = ((t[i] - t[j]) > TOL) & ((c[i] - c[j]) < -TOL)
    assert b.any()
    return np.stack([i[b], j[b]], axis=1)


def train_student(cohort, features, outer, work, risks):
    tr = np.flatnonzero(cohort.split.ne(outer))
    va = np.flatnonzero(cohort.split.eq(outer))
    pairs = select_pairs(risks, cohort.iloc[tr])
    n_within = int((risks.inner.to_numpy()[pairs[:, 0]] == risks.inner.to_numpy()[pairs[:, 1]]).sum())
    seed_everything(SEED)
    data = RadiomicsDataset(cohort, features, tr)
    train = loader(data, tr, shuffle=True, merge_tail=True)
    val = loader(data, va)
    model = DeepSurv(413, dropout=DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    training_features = data.features[tr].to(DEVICE)
    generator = np.random.default_rng(SEED)
    checkpoint = work / 'student'
    checkpoint.mkdir()
    joblib.dump(data.preprocessor, checkpoint / 'preprocessor.joblib')
    best, selected, history = -np.inf, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        # Shuffle the complete fold-wide pair pool. Each eligible pair is used once per epoch.
        chunks = np.array_split(generator.permutation(len(pairs)), len(train))
        losses = []
        for (ct, event, time, _), block in zip(train, chunks, strict=True):
            score = model(ct.to(DEVICE))
            cox = survival_loss(score, time.to(DEVICE), event.to(DEVICE), 'cox')
            if len(block):
                nodes, local = np.unique(pairs[block], return_inverse=True)
                indices = local.reshape(-1, 2)
                pair_risks = model(training_features[nodes])
                margin = pair_risks[indices[:, 0]] - pair_risks[indices[:, 1]]
                kd = F.softplus(-margin / STUDENT_TEMP).mean()
            else:
                kd = cox.new_zeros(())
            loss = cox + KD_WEIGHT * kd
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite objective in fold {outer}')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append([cox.item(), kd.item()])
        score = evaluate_risks(model, val).loc[cohort.case_id.iloc[va]].to_numpy()
        cindex = concordance_index_censored(cohort.event.iloc[va].to_numpy(bool),
                                           cohort.time.iloc[va].to_numpy(np.float32), score)[0]
        cox, kd = np.mean(losses, axis=0)
        row = dict(fold=outer, epoch=epoch, train_cox=cox, train_pairwise=kd, val_cindex=cindex)
        history.append(row)
        print('STUDENT', row, flush=True)
        if cindex > best:
            best, selected = cindex, epoch
            torch.save(model.state_dict(), checkpoint / 'best_model.pth')
        if epoch - selected >= PATIENCE:
            break
    model.load_state_dict(torch.load(checkpoint / 'best_model.pth', map_location=DEVICE, weights_only=True))
    output = HERE / 'results' / f'fold_{outer}'
    metrics = evaluate_survival(model, loader(data, tr), val, DEVICE, save_dir=output)
    np.testing.assert_allclose(metrics['val_cindex'], best, atol=1e-12)
    pd.DataFrame(history).to_csv(output / 'epochs.csv', index=False)
    result = dict(fold=outer, selected_epoch=selected, training_pairs=len(pairs),
                  within_inner_model_pairs=n_within, across_inner_model_pairs=len(pairs) - n_within,
                  **{k: metrics[k] for k in METRICS})
    (output / 'completed.json').write_text(json.dumps(result, indent=2) + '\n')
    print('COMPLETE', result, flush=True)


def validate_and_summarize(cohort):
    from diagnose import analyze, MODELS, PATHS, aligned
    folders = {name: THESIS / PATHS[path] for name, path in MODELS.items()}
    folders['Pairwise KD'] = HERE / 'results'
    rows = []
    for outer in FOLDS:
        risk, _, time, event = aligned(folders, outer)
        row = json.loads((folders['Pairwise KD'] / f'fold_{outer}/completed.json').read_text())
        tr = pd.read_csv(folders['Pairwise KD'] / f'fold_{outer}/train_predictions.csv')
        e, t = tr['dfs.status'].to_numpy(bool), tr['dfs.month'].to_numpy(np.float32)
        np.testing.assert_allclose(row['train_cindex'], concordance_index_censored(e, t, tr.risk_score)[0])
        np.testing.assert_allclose(row['val_cindex'], concordance_index_censored(event, time, risk['Pairwise KD'])[0])
        for month in (36, 60):
            auc = cumulative_dynamic_auc(Surv.from_arrays(e, t), Surv.from_arrays(event, time),
                                         risk['Pairwise KD'], [month])[0][0]
            np.testing.assert_allclose(row[f'auc_{month}m'], auc, atol=1e-9, rtol=0)
        rows.append(row)
    frame = pd.DataFrame(rows)
    reference = pd.read_csv(THESIS / 'Test65风险尺度匹配/fold_metrics.csv')
    reference = reference[reference.model.eq('KL Test65 matched')]
    comparison = pd.DataFrame([reference[METRICS].mean(), frame[METRICS].mean()],
                              index=['尺度匹配 KL', 'Pairwise KD'])
    frame.to_csv(HERE / 'pairwise_fold_metrics.csv', index=False)
    comparison.to_csv(HERE / 'pairwise_summary.csv', index_label='model')
    analyze(folders, HERE)
    with (HERE / 'report.md').open('a') as out:
        out.write('\n## 全训练折 Pairwise KD\n\n' + comparison.to_markdown(floatfmt='.4f') + '\n\n'
                  '固定 λ=1、学生温度 1。维持 batch Cox，在每个 epoch 遍历外层训练折中所有筛选出的 B 组对。'
                  '每个外层折使用四个内层留出块，以各内层 FIT 的风险均值和标准差对齐分数。'
                  '不同内层模型之间对齐后的分数用于构造跨块患者对，仍可能存在尺度之外的模型差异。'
                  '内层模型仅用各自 STOP 选轮，最终学生沿用历史基准的外层验证 C-index 选轮。'
                  '只蒸馏 B 组，C 组由 Cox 监督间接保护。\n')
    print(comparison.to_string(), flush=True)
    (HERE / 'verification.json').write_text(json.dumps(dict(folds=5, metrics_recomputed=True,
          target_predictions_cross_fitted=True, gpu=True), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('launch', 'supervise', 'fold', 'summarize'))
    parser.add_argument('--fold', type=int, choices=FOLDS)
    args = parser.parse_args()
    logs = HERE / 'logs'
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    if args.task != 'summarize' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if args.task == 'launch':
        logs.mkdir(exist_ok=True)
        with (HERE / 'launch.lock').open('x'):
            pass
        with (logs / 'supervisor.log').open('w') as log:
            worker = subprocess.Popen([sys.executable, '-u', __file__, 'supervise'], env=env,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print('GPU supervisor', worker.pid, flush=True)
        return
    torch.set_num_threads(1)
    cohort, features = load_inputs()
    if args.task == 'fold':
        if args.fold is None:
            parser.error('fold requires --fold')
        work = HERE / 'private' / f'fold_{args.fold}'
        work.mkdir(parents=True, exist_ok=True)
        train_student(cohort, features, args.fold, work, cross_fit(cohort, features, args.fold, work))
    elif args.task == 'summarize':
        validate_and_summarize(cohort)
    else:
        jobs = []
        for fold in FOLDS:
            with (logs / f'fold_{fold}.log').open('w') as out:
                jobs.append(subprocess.Popen([sys.executable, '-u', __file__, 'fold', '--fold', str(fold)],
                                             env=env, stdout=out, stderr=subprocess.STDOUT))
        codes = [job.wait() for job in jobs]
        if any(codes):
            raise RuntimeError(f'Fold failures: {codes}')
        validate_and_summarize(cohort)


if __name__ == '__main__':
    main()
