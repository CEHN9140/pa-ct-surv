"""Test65 distillation with full-fold KL and unchanged mini-batch Cox."""
import argparse
import hashlib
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
import yaml

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
ROOT = THESIS.parent
sys.path.insert(0, str(ROOT))
from cox_utils import evaluate_survival
from ct_radiomics_train import load_training_risks
from dataset import RadiomicsDataset, build_dataloader, load_radiomics_cohort, load_radiomics_features
from loss import risk_set_listwise_kd, survival_loss
from model.radiomics import DeepSurv
from utils import seed_everything

REFERENCE = THESIS / 'Test65风险尺度匹配'
DEVICE = torch.device('cuda')
FOLDS = range(5)
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


def student_log_probs(risk, eligible, temperature):
    logits = risk.flatten() / temperature
    return logits - torch.logsumexp(logits.masked_fill(~eligible, -torch.inf), dim=1, keepdim=True)


def teacher_components(teacher, time, event, temperature):
    eligible = time[None, :] >= time[event][:, None]
    if not eligible.size(0):
        raise ValueError('Full risk-set KL requires at least one event')
    log_probs = student_log_probs(teacher.detach(), eligible, temperature)
    probability = log_probs.masked_fill(~eligible, -torch.inf).exp()
    return eligible, log_probs, probability


def component_kl(risk, eligible, teacher_log_prob, prob, temperature):
    student = student_log_probs(risk, eligible, temperature)
    return (prob * (teacher_log_prob - student)).sum(dim=1) * temperature**2


def preflight():
    times = torch.tensor([3., 3., 5., 8., 9.], dtype=torch.float64)
    event = torch.tensor([True, True, False, True, False])
    t = torch.tensor([3., 1., 2., .1, -.4], dtype=torch.float64)
    s = torch.tensor([2., .5, .2, -.7, .8], dtype=torch.float64, requires_grad=True)
    for temperature in (1., 8.):
        eligible, logp, prob = teacher_components(t, times, event, temperature)
        actual = component_kl(s, eligible, logp, prob, temperature).mean()
        reference = risk_set_listwise_kd(s, t, times, event, temperature)
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(actual, s)[0], torch.autograd.grad(reference, s)[0],
                                   atol=1e-12, rtol=1e-12)
        assert eligible.sum(dim=1).tolist() == [5, 5, 2]
    print('Vectorized KL values, gradients and tied-event risk sets match existing loss', flush=True)


def inputs():
    cfg = yaml.safe_load((REFERENCE / 'results/kl/run_config.yaml').read_text())
    underlying = yaml.safe_load((THESIS / '03_病理CT教师/结果/run_config.yaml').read_text())
    assert cfg['teacher'] == 'Test65 k4_w0.1' and cfg['distill_mode'] == 'listwise_kd'
    assert (cfg['alpha_kd'], cfg['kd_temperature'], cfg['kd_only']) == (10, 8, False)
    for key, path_key in [('cohort_sha256', 'cohort_csv'), ('feature_sha256', 'feature_file')]:
        assert hashlib.sha256(Path(underlying[path_key]).read_bytes()).hexdigest() == cfg[key]
    c = load_radiomics_cohort(underlying['cohort_csv'])
    x = load_radiomics_features(underlying['feature_file'], c)
    assert x.shape == (721, 413) and c.event.sum() == 251 and c.case_id.is_unique
    return cfg, c, x


def predict(model, loader):
    model.eval()
    risks = []
    with torch.no_grad():
        for ct, _, _, _ in loader:
            risks.extend(model(ct.to(DEVICE)).cpu().tolist())
    return np.asarray(risks, dtype=np.float32)


def gradient_components(model, x, times, event, eligible, t_logp, prob, cfg):
    model.eval()
    r = model(x)
    tau, weight = cfg['kd_temperature'], cfg['alpha_kd']
    logits = r.expand_as(eligible)
    hard = torch.logsumexp(logits.masked_fill(~eligible, -torch.inf), dim=1) - r[event]
    soft = weight * component_kl(r, eligible, t_logp, prob, tau)
    params = tuple(model.parameters())
    rows = []
    for i, (cox, kd) in enumerate(zip(hard, soft, strict=True)):
        g_cox = torch.cat([g.flatten() for g in torch.autograd.grad(cox, params, retain_graph=True)])
        g_kd = torch.cat([g.flatten() for g in torch.autograd.grad(kd, params, retain_graph=True)])
        denom = g_cox.norm() * g_kd.norm()
        if denom > 1e-12:
            rows.append(dict(risk_set_size=int(eligible[i].sum()), cox_grad=g_cox.norm().item(),
                             weighted_kd_grad=g_kd.norm().item(), cosine=((g_cox @ g_kd) / denom).item()))
    return pd.DataFrame(rows)


def train_fold(cfg, cohort, features, fold):
    tr = np.flatnonzero(cohort.split.ne(fold))
    va = np.flatnonzero(cohort.split.eq(fold))
    relative = f'fold_{fold}/train_predictions.csv'
    target_path = Path(cfg['teacher_results']) / relative
    assert hashlib.sha256(target_path.read_bytes()).hexdigest() == cfg['target_sha256'][relative]
    train_patients = cohort.iloc[tr]
    targets = load_training_risks(target_path, train_patients)
    target = torch.tensor([targets[key] for key in train_patients.case_id], device=DEVICE, dtype=torch.float32)
    times = torch.as_tensor(train_patients.time.to_numpy(np.float32), device=DEVICE)
    event = torch.as_tensor(train_patients.event.to_numpy(bool), device=DEVICE)
    tau = cfg['kd_temperature']
    eligible, logp, prob = teacher_components(target, times, event, tau)
    data = RadiomicsDataset(cohort, features, tr)
    x = data.features[tr].to(DEVICE)
    train = build_dataloader(data, tr, batch_size=cfg['batch_size'], shuffle=True, num_workers=0,
                             merge_tail=True, pin_memory=True)
    train_eval = build_dataloader(data, tr, batch_size=cfg['batch_size'], num_workers=0)
    val = build_dataloader(data, va, batch_size=cfg['batch_size'], num_workers=0)
    validation = cohort.iloc[va]
    e, t = validation.event.to_numpy(bool), validation.time.to_numpy(np.float32)
    out, check = (HERE / name / f'fold_{fold}' for name in ('results', 'checkpoints'))
    out.mkdir(parents=True)
    check.mkdir(parents=True)
    joblib.dump(data.preprocessor, check / 'preprocessor.joblib')
    seed_everything(cfg['seed'])
    student = DeepSurv(413, dropout=cfg['dropout']).to(DEVICE)
    optimizer = torch.optim.Adam(student.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    best, selected, history = -np.inf, 0, []
    for epoch in range(1, cfg['num_epochs'] + 1):
        student.train()
        parts = []
        for step, (ct, events, time, _) in enumerate(train):
            cox = survival_loss(student(ct.to(DEVICE)), time.to(DEVICE), events.to(DEVICE), 'cox')
            # Use fresh full-fold scores at current parameters. Keep Cox/dropout RNG
            # independent of the extra distillation forward pass.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.cuda.manual_seed(cfg['seed'] + epoch * len(train) + step)
                kd = component_kl(student(x), eligible, logp, prob, tau).mean()
            loss = cox + cfg['alpha_kd'] * kd
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in fold {fold}')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            parts.append([cox.item(), kd.item()])
        val_c = concordance_index_censored(e, t, predict(student, val))[0]
        cox, kd = np.mean(parts, axis=0)
        history.append(dict(fold=fold, epoch=epoch, cox=cox, full_kd=kd, val_cindex=val_c))
        print(history[-1], flush=True)
        if val_c > best:
            best, selected = val_c, epoch
            torch.save(student.state_dict(), check / 'best_model.pth')
        if epoch - selected >= cfg['patience']:
            break
    pd.DataFrame(history).to_csv(out / 'epochs.csv', index=False)
    student.load_state_dict(torch.load(check / 'best_model.pth', map_location=DEVICE, weights_only=True))
    metrics = evaluate_survival(student, train_eval, val, DEVICE, save_dir=out)
    np.testing.assert_allclose(metrics['val_cindex'], best, rtol=0, atol=1e-12)
    for name, checkpoint in [('full', check), ('batch', REFERENCE / 'checkpoints/kl' / f'fold_{fold}')]:
        student.load_state_dict(torch.load(checkpoint / 'best_model.pth', map_location=DEVICE, weights_only=True))
        table = gradient_components(student, x, times, event, eligible, logp, prob, cfg)
        table.assign(fold=fold, model=name).to_csv(out / f'gradients_{name}.csv', index=False)
    row = dict(fold=fold, selected_epoch=selected, training_patients=len(tr),
               components=int(eligible.size(0)), **{key: metrics[key] for key in METRICS})
    (out / 'completed.json').write_text(json.dumps(row, indent=2) + '\n')
    print('COMPLETE', row, flush=True)


def verify_fold(cohort, fold, folder):
    arrays = {}
    for split, mask in [('train', cohort.split.ne(fold)), ('val', cohort.split.eq(fold))]:
        p = pd.read_csv(folder / f'{split}_predictions.csv', dtype={'case_id': str}).set_index('case_id', verify_integrity=True)
        expected = cohort.loc[mask].set_index('case_id')
        assert set(p.index) == set(expected.index)
        expected = expected.loc[p.index]
        t, e, r = p['dfs.month'].to_numpy(np.float32), p['dfs.status'].to_numpy(bool), p.risk_score.to_numpy()
        np.testing.assert_array_equal(t, expected.time.to_numpy(np.float32))
        np.testing.assert_array_equal(e, expected.event.to_numpy(bool))
        arrays[split] = (e, t, r)
    train, val = arrays['train'], arrays['val']
    values = [concordance_index_censored(*train)[0], concordance_index_censored(*val)[0]]
    values.extend(cumulative_dynamic_auc(Surv.from_arrays(*train[:2]), Surv.from_arrays(*val[:2]),
                                         val[2], [month])[0][0] for month in (36, 60))
    i, j = np.where(val[0][:, None] & ((val[1][:, None] < val[1]) |
                     ((val[1][:, None] == val[1]) & ~val[0])))
    margin = val[2][i] - val[2][j]
    correct = np.where(np.abs(margin) <= 1e-8, .5, margin > 0)
    return dict(zip([*METRICS, 'EE', 'EC'], [*values, correct[val[0][j]].mean(), correct[~val[0][j]].mean()]))


def summarize(cohort):
    rows, gradients = [], []
    for fold in FOLDS:
        folder = HERE / 'results' / f'fold_{fold}'
        stored = json.loads((folder / 'completed.json').read_text())
        for model, out in [('full', folder), ('batch', REFERENCE / 'results/kl' / f'fold_{fold}')]:
            verified = verify_fold(cohort, fold, out)
            if model == 'full':
                np.testing.assert_allclose([verified[k] for k in METRICS], [stored[k] for k in METRICS], atol=1e-9, rtol=0)
            rows.append(dict(fold=fold, model=model, **verified))
            g = pd.read_csv(folder / f'gradients_{model}.csv')
            gradients.append(dict(fold=fold, model=model, defined_components=len(g),
                                  mean_cosine=g.cosine.mean(), fraction_negative=(g.cosine < 0).mean(),
                                  cox_grad=g.cox_grad.mean(), weighted_kd_grad=g.weighted_kd_grad.mean()))
    r, g = pd.DataFrame(rows), pd.DataFrame(gradients)
    r.to_csv(HERE / 'fold_metrics.csv', index=False)
    g.to_csv(HERE / 'gradient_summary.csv', index=False)
    means = r.groupby('model').mean().drop(columns='fold')
    means.to_csv(HERE / 'summary.csv')
    (HERE / 'report.md').write_text(
        '# Test65 完整风险集 KL 蒸馏\n\n'
        '固定 Test65 尺度匹配目标、λ10、温度 8、温度平方补偿、原 DeepSurv 和 mini-batch Cox。'
        '每次参数更新以当前学生参数重算全训练折风险，再对所有事件的完整风险集取平均 KL。'
        '沿用原 v8 五折、单种子和外层 Val C-index 选轮。'
        '这是 [Component-wise KL](https://proceedings.mlr.press/v306/deng26p.html) 的 Cox 风险集适配。\n\n'
        + means.to_markdown(floatfmt='.4f') + '\n\n'
        '## 逐风险集梯度诊断\n\n'
        '在两组所选 checkpoint 上以 eval 模式回放相同完整风险集。计算单个事件的 Cox 分量与'
        '加权 KL 分量在学生参数上的梯度余弦，零范数组件从余弦统计中排除。'
        '结果描述选中 checkpoint 的局部关系。\n\n'
        + g.groupby('model').mean().drop(columns='fold').to_markdown(floatfmt='.4f') + '\n')
    (HERE / 'verification.json').write_text(json.dumps(dict(folds=5, recomputed=True, gpu=True), indent=2) + '\n')
    print(means.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('launch', 'supervise', 'fold', 'summarize', 'preflight'))
    parser.add_argument('--fold', type=int, choices=FOLDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.task == 'preflight':
        preflight()
        return
    logs = HERE / 'logs'
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    if args.task != 'summarize' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if args.task == 'launch':
        preflight()
        logs.mkdir(exist_ok=True)
        with (HERE / 'launch.lock').open('x'):
            pass
        with (logs / 'supervisor.log').open('w') as log:
            job = subprocess.Popen([sys.executable, '-u', __file__, 'supervise'], env=env,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        print('CUDA supervisor', job.pid, flush=True)
        return
    cfg, c, x = inputs()
    if args.task == 'fold':
        if args.fold is None:
            parser.error('fold requires --fold')
        train_fold(cfg, c, x, args.fold)
    elif args.task == 'summarize':
        summarize(c)
    else:
        jobs = []
        for fold in FOLDS:
            with (logs / f'fold_{fold}.log').open('w') as out:
                jobs.append(subprocess.Popen([sys.executable, '-u', __file__, 'fold', '--fold', str(fold)],
                                             env=env, stdout=out, stderr=subprocess.STDOUT))
        codes = [job.wait() for job in jobs]
        if any(codes):
            raise RuntimeError(f'Fold exit codes: {codes}')
        summarize(c)


if __name__ == '__main__':
    main()
