"""Three sequential thesis comparisons on the original pact_v8 folds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.svm import FastSurvivalSVM
from sksurv.util import Surv
import torch
from torch import nn
import yaml

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
ROOT = THESIS.parent
sys.path.insert(0, str(ROOT))
from dataset import (RadiomicsPaDataset, build_dataloader, load_radiomics_cohort,
                     load_radiomics_features, radiomics_feature_groups)
from loss import cox_loss
from model.fusion import GatedFusion
from model.radiomics import DeepSurv, RadiomicsTeacher
from utils import seed_everything

FOLDS = range(5)
CORE = ('01_单模态病理', '02_单模态CT', '03_病理CT教师', '04_CT学生_KL')
LABELS = ('单模态病理', '单模态 CT', '本文教师', '本文 CT 学生')
FUSION = ('Concatenation', 'Gated Fusion', 'Bilinear Fusion', 'Self-Attention', 'Co-Attention', 'Late Fusion', 'Cross-Attention')
COX_PH = 'CoxPH (ridge)'
CLASSIC = (COX_PH, 'Elastic-Net Cox', 'Random Survival Forest', 'Gradient Boosting Survival', 'Survival SVM')
CT_MODELS = (*CLASSIC, 'DeepSurv', 'CT Student KD-KL')
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m', 'val_EE', 'val_EC']


def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def inputs():
    cfg = yaml.safe_load((THESIS / CORE[2] / '结果/run_config.yaml').read_text())
    student = yaml.safe_load((THESIS / CORE[3] / '结果/run_config.yaml').read_text())
    assert (cfg['alignment_topk'], cfg['alignment_weight']) == (2, 10.)
    assert (student['alpha_kd'], student['kd_temperature'], student['hidden_dims']) == (10., 8., [128, 64])
    assert Path(student['teacher_results']).resolve() == (THESIS / CORE[2] / '结果').resolve()
    for key, file in [('cohort_sha256', cfg['cohort_csv']), ('feature_sha256', cfg['feature_file'])]:
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == cfg[key] == student[key]
    c = load_radiomics_cohort(cfg['cohort_csv'])
    x = load_radiomics_features(cfg['feature_file'], c)
    assert x.shape == (721, 413) and c.event.sum() == 251 and c.case_id.is_unique
    return c, x, cfg


def indices(c, fold):
    return np.flatnonzero(c.split.ne(fold)), np.flatnonzero(c.split.eq(fold))


def endpoints(c, idx):
    patients = c.iloc[idx]
    return Surv.from_arrays(patients.event.to_numpy(bool), patients.time.to_numpy(np.float32))


def metrics(c, fold, rt, rv):
    tr, va = indices(c, fold)
    yt, yv = endpoints(c, tr), endpoints(c, va)
    e, t = yv['event'], yv['time']
    rt, rv = np.asarray(rt), np.asarray(rv)
    assert np.isfinite(rt).all() and np.isfinite(rv).all()
    assert rt.shape == (len(tr),) and rv.shape == (len(va),)
    ci = concordance_index_censored(e, t, rv)[0]
    i, j = np.where(e[:, None] & ((t[:, None] < t) | ((t[:, None] == t) & ~e)))
    margin = rv[i] - rv[j]
    correct = np.where(np.abs(margin) <= 1e-8, .5, margin > 0)
    np.testing.assert_allclose(ci, correct.mean(), atol=1e-12, rtol=0)
    return dict(train_cindex=concordance_index_censored(yt['event'], yt['time'], rt)[0],
                val_cindex=ci, val_EE=correct[e[j]].mean(), val_EC=correct[~e[j]].mean(),
                **{f'auc_{m}m': cumulative_dynamic_auc(yt, yv, rv, [m])[0][0] for m in (36, 60)})


def core_risks(c, fold, index):
    folder = THESIS / CORE[index] / '结果'
    output = []
    for split, idx in zip(('train', 'val'), indices(c, fold), strict=True):
        expected = c.iloc[idx].set_index('pa_id' if index == 0 else 'ct_id')
        p = pd.read_csv(folder / f'fold_{fold}/{split}_predictions.csv', dtype={'case_id': str}).set_index('case_id', verify_integrity=True)
        assert set(expected.index) == set(p.index)
        p = p.loc[expected.index]
        np.testing.assert_array_equal(p['dfs.status'].to_numpy(bool), expected.event.to_numpy(bool))
        np.testing.assert_array_equal(p['dfs.month'].to_numpy(np.float32), expected.time.to_numpy(np.float32))
        output.append(p.risk_score.to_numpy())
    result = metrics(c, fold, *output)
    saved = pd.read_csv(folder / 'metrics.csv', dtype={'fold': str}).set_index('fold').loc[str(fold)]
    for key in METRICS[:4]:
        np.testing.assert_allclose(result[key], float(saved[key]), atol=1e-9, rtol=0)
    return output


def report(stage, rows, notes):
    out = HERE / stage
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    assert set(table.groupby('model').size()) == {5}
    table.to_csv(out / 'fold_metrics.csv', index=False)
    summary = table.groupby('model', sort=False)[METRICS].mean()
    summary.to_csv(out / 'summary.csv')
    extra = ''
    if 'inference_ms' in table:
        complexity = table.groupby('model', sort=False).agg(
            complexity_type=('complexity_type', 'first'), units_mean=('complexity_units', 'mean'),
            model_MB=('model_MB', 'mean'), inference_ms=('inference_ms', 'mean'))
        complexity.to_csv(out / 'complexity.csv')
        extra = '\n\n## 复杂度和 CPU 单病例推理\n\n' + complexity.to_markdown(floatfmt='.4f')
    (out / 'report.md').write_text(f'# {stage}\n\n{notes}\n\n' + summary.to_markdown(floatfmt='.4f') + extra + '\n')
    print(stage, '\n', summary.to_string(), flush=True)


def modalities(c):
    rows = [dict(model=name, fold=f, **metrics(c, f, *core_risks(c, f, index)))
            for index, name in enumerate(LABELS) for f in FOLDS]
    report('01_模态输入对比', rows,
           '复算毕业论文的四个基础模型。721 例、251 个 DFS 事件，原 pact_v8 五折。'
           '本文教师采用病理 Query、CT Key/Value、注意力池化和患者级拼接，PAMT Top2、权重 10。'
           '本文 CT 学生采用原 DeepSurv 架构与对应教师的经典 Batch KD-KL。神经网络沿用原外层 Val C-index 选轮。')


class FusionTeacher(RadiomicsTeacher):
    """Common Radiomics groups, ABMIL stem and 512→256→128→1 risk head."""
    def __init__(self, groups, name, dropout):
        super().__init__(413, fusion_type='crossattention', feature_groups=groups, dropout=dropout)
        self.strategy = name
        with torch.random.fork_rng(devices=[]):
            if name == 'Gated Fusion':
                self.gate = GatedFusion(dropout_rate=dropout).gate
            elif name == 'Bilinear Fusion':
                self.low_pa, self.low_ct = nn.Linear(256, 16), nn.Linear(256, 16)
            elif name == 'Co-Attention':
                self.reverse_attn = nn.MultiheadAttention(256, 1, dropout=dropout, batch_first=True)
        if name not in ('Cross-Attention', 'Self-Attention', 'Co-Attention'):
            del self.coattn, self.pa_projection, self.cross_pool
        del self.ct_risk

    def pool(self, tokens):
        return (tokens * self.cross_pool(tokens).softmax(dim=1)).sum(dim=1)

    def forward(self, ct, pa):
        _, path, _, patches = self.pa_branch(pa, return_patch_features=True)
        tokens = torch.stack([encoder(ct[:, cols]) for encoder, cols in
                              zip(self.ct_encoders, self.feature_groups.values(), strict=True)], dim=1)
        if self.strategy in ('Cross-Attention', 'Self-Attention', 'Co-Attention'):
            q = self.pa_projection(patches)
            if self.strategy == 'Self-Attention':
                mixed = torch.cat([q, tokens], dim=1)
                guided, _ = self.coattn(mixed, mixed, mixed, need_weights=False)
                ct_guided, path_guided = guided[:, q.shape[1]:], guided[:, :q.shape[1]]
                path = self.pool(path_guided)
            else:
                ct_guided, _ = self.coattn(q, tokens, tokens, need_weights=False)
                if self.strategy == 'Co-Attention':
                    path_guided, _ = self.reverse_attn(tokens, q, q, need_weights=False)
                    path = self.pool(path_guided)
            ct_feature = self.pool(ct_guided)
        else:
            ct_feature = tokens.mean(dim=1)
            if self.strategy == 'Gated Fusion':
                gate = self.gate(torch.cat([ct_feature, path], dim=1))
                ct_feature, path = gate * ct_feature, (1 - gate) * path
            elif self.strategy == 'Bilinear Fusion':
                product = (self.low_pa(path)[:, :, None] * self.low_ct(ct_feature)[:, None, :]).flatten(1)
                ct_feature = torch.nn.functional.normalize(product.sign() * (product.abs() + 1e-8).sqrt(), dim=1)
        return self.fusion(ct_feature, path)


def gpu_fusion(name, c, x, cfg):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for training fusion heads')
    device = torch.device('cuda')
    groups = radiomics_feature_groups(list(x.columns), 'class')
    for fold in FOLDS:
        tr, va = indices(c, fold)
        seed_everything(cfg['seed'])
        data = RadiomicsPaDataset(c, x, tr)
        model = FusionTeacher(groups, name, cfg['dropout']).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        batch = cfg['batch_size']
        train = build_dataloader(data, tr, batch_size=batch, shuffle=True, merge_tail=True)
        tr_eval = build_dataloader(data, tr, batch_size=batch)
        val = build_dataloader(data, va, batch_size=batch)

        @torch.no_grad()
        def predict(loader):
            model.eval()
            return torch.cat([model(ct.cuda(), pa.cuda()).cpu() for ct, pa, *_ in loader]).numpy()

        e, t = endpoints(c, va)['event'], endpoints(c, va)['time']
        out = HERE / '02_融合策略对比' / 'runs' / name / f'fold_{fold}'
        out.mkdir(parents=True, exist_ok=False)
        best, epoch_at_best, history = -np.inf, 0, []
        for epoch in range(1, cfg['num_epochs'] + 1):
            model.train()
            losses = []
            for ct, pa, ev, ti, _ in train:
                loss = cox_loss(model(ct.cuda(), pa.cuda()), ti.cuda(), ev.cuda())
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite Cox objective')
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            score = concordance_index_censored(e, t, predict(val))[0]
            history.append(dict(epoch=epoch, train_batch_cox=np.mean(losses), val_cindex=score))
            if score > best:
                best, epoch_at_best = score, epoch
                torch.save(model.state_dict(), out / 'best_model.pth')
            if epoch - epoch_at_best >= cfg['patience']:
                break
        model.load_state_dict(torch.load(out / 'best_model.pth', map_location=device, weights_only=True))
        rt, rv = predict(tr_eval), predict(val)
        np.savez_compressed(out / 'predictions.npz', train=rt, val=rv)
        joblib.dump(data.preprocessor, out / 'preprocessor.joblib')
        pd.DataFrame(history).to_csv(out / 'epochs.csv', index=False)
        dump(out / 'completed.json', dict(model=name, fold=fold, epoch=epoch_at_best,
              **metrics(c, fold, rt, rv)))
        print('FUSION COMPLETE', name, fold, best, flush=True)


def late_fusion(c):
    rows = []
    for fold in FOLDS:
        risks = [core_risks(c, fold, index) for index in (0, 1)]
        z = [(tuple((split - train.mean()) / train.std() for split in (train, val)))
             for train, val in risks]
        tr, va = ((a+b)*.5 for a, b in zip(*z, strict=True))
        rows.append(dict(model='Late Fusion', fold=fold, **metrics(c, fold, tr, va)))
    return rows


def estimator(name):
    if name == COX_PH:
        return CoxPHSurvivalAnalysis(alpha=1., ties='breslow', n_iter=500)
    if name == 'Elastic-Net Cox':
        return CoxnetSurvivalAnalysis(l1_ratio=.5, n_alphas=50, alpha_min_ratio=.02, max_iter=100000)
    if name == 'Random Survival Forest':
        return RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=5,
                                    random_state=123, n_jobs=1)
    if name == 'Gradient Boosting Survival':
        return GradientBoostingSurvivalAnalysis(loss='coxph', n_estimators=100, learning_rate=.1,
                                                max_depth=3, random_state=123)
    return FastSurvivalSVM(alpha=1, rank_ratio=1., optimizer='avltree', max_iter=1000, random_state=123)


def fit_classic(name, c, x, fold):
    tr, va = indices(c, fold)
    out = HERE / '03_CT生存模型对比' / 'runs' / name / f'fold_{fold}'
    out.mkdir(parents=True, exist_ok=False)
    model = estimator(name)
    scaler = StandardScaler().fit(x.iloc[tr])
    a, b = scaler.transform(x.iloc[tr]), scaler.transform(x.iloc[va])
    y = endpoints(c, tr)
    selected = {}
    if name == 'Elastic-Net Cox':
        fi, si = next(StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=123 + fold)
                      .split(tr, c.event.iloc[tr]))
        fit, stop = tr[fi], tr[si]
        inner = StandardScaler().fit(x.iloc[fit])
        path = model.fit(inner.transform(x.iloc[fit]), endpoints(c, fit))
        v = inner.transform(x.iloc[stop])
        ye = endpoints(c, stop)
        scores = [concordance_index_censored(ye['event'], ye['time'], path.predict(v, alpha=alpha))[0]
                  for alpha in path.alphas_]
        alpha = float(path.alphas_[np.argmax(scores)])
        model = CoxnetSurvivalAnalysis(l1_ratio=.5, alphas=[alpha], max_iter=100000)
        selected['alpha'] = alpha
    if name == COX_PH:
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            warnings.simplefilter('error', category=RuntimeWarning)
            model.fit(a, y)
        if not np.isfinite(model.coef_).all():
            raise FloatingPointError('Nonfinite CoxPH coefficients')
        selected['alpha'] = 1.
    else:
        model.fit(a, y)
    pipe = make_pipeline(scaler, model)
    joblib.dump(pipe, out / 'pipeline.joblib', compress=0)
    joblib.dump(model, out / 'model.joblib', compress=0)
    dump(out / 'completed.json', dict(model=name, fold=fold, selected=selected,
         **metrics(c, fold, pipe.predict(x.iloc[tr]), pipe.predict(x.iloc[va]))))
    print('CT COMPLETE', name, fold, selected, flush=True)


def benchmark(predict, x):
    # Exclude model loading and disk I/O; include the already fitted scaler.
    one = [x.iloc[[i]] for i in range(min(32, len(x)))]
    for case in one:
        predict(case)
    repeats = []
    for _ in range(5):
        start = time.perf_counter_ns()
        for case in one:
            predict(case)
        repeats.append((time.perf_counter_ns() - start) / len(one) / 1e6)
    return float(np.median(repeats))


def ct_summary(c, x):
    rows = []
    for name in CT_MODELS:
        for fold in FOLDS:
            tr, va = indices(c, fold)
            if name in CLASSIC:
                out = HERE / '03_CT生存模型对比' / 'runs' / name / f'fold_{fold}'
                saved = json.loads((out / 'completed.json').read_text())
                pipe = joblib.load(out / 'pipeline.joblib')
                model = pipe.steps[-1][1]
                predict = pipe.predict
                size = (out / 'model.joblib').stat().st_size
                if hasattr(model, 'estimators_'):
                    trees = np.asarray(model.estimators_, dtype=object).flatten()
                    units = sum(tree.tree_.node_count for tree in trees)
                    kind = 'tree nodes'
                    details = dict(trees=len(trees))
                else:
                    units = model.coef_.size
                    kind = 'nonzero coefficients' if name == 'Elastic-Net Cox' else 'coefficients'
                    if name == 'Elastic-Net Cox':
                        units = np.count_nonzero(model.coef_)
                    details = dict(selected=saved['selected'])
                result = metrics(c, fold, predict(x.iloc[tr]), predict(x.iloc[va]))
                np.testing.assert_allclose([result[k] for k in METRICS], [saved[k] for k in METRICS],
                                           atol=1e-9, rtol=0)
            else:
                index = 1 if name == 'DeepSurv' else 3
                ck = THESIS / CORE[index] / '模型与配置' / f'fold_{fold}'
                model = DeepSurv(413).eval()
                model.load_state_dict(torch.load(ck / 'best_model.pth', map_location='cpu', weights_only=True))
                scaler = joblib.load(ck / 'preprocessor.joblib')

                @torch.inference_mode()
                def predict(raw):
                    return model(torch.from_numpy(scaler.transform(raw).astype(np.float32))).numpy()

                risks = core_risks(c, fold, index)
                for idx, expected in zip((tr, va), risks, strict=True):
                    np.testing.assert_allclose(predict(x.iloc[idx]), expected, atol=2e-5, rtol=2e-5)
                result = metrics(c, fold, *risks)
                units, kind = sum(p.numel() for p in model.parameters()), 'parameters'
                size, details = (ck / 'best_model.pth').stat().st_size, {}
            rows.append(dict(model=name, fold=fold, model_MB=size/1e6, complexity_type=kind,
                             complexity_units=int(units), inference_ms=benchmark(predict, x.iloc[va]),
                             details=json.dumps(details), **result))
    report('03_CT生存模型对比', rows,
           '全部使用原 pact_v8 的 413 维 Radiomics 和训练折标准化。DeepSurv 与本文学生复用原 GPU 五折预测，'
           '沿用外层验证 C-index 选轮。传统模型使用 scikit-survival 官方 CPU 实现。Elastic-Net 的 α 仅在外层训练折内部选择，'
           '其余传统模型使用预设配置。无惩罚 CoxPH 的高维拟合出现病态矩阵，表中五折统一使用 CoxPH 岭惩罚 α=1。'
           '推理采用同一单线程 CPU，'
           '预热后逐病例计时，含标准化。模型 MB 使用模型本体序列化文件大小。线性 Survival SVM 报告系数数量。')


def workers(jobs, stage, limit):
    from concurrent.futures import ThreadPoolExecutor
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg')
    folder = HERE / 'logs' / stage
    folder.mkdir(parents=True, exist_ok=True)

    def run(arg):
        with (folder / ('_'.join(arg[1:]) + '.log')).open('w') as log:
            return arg, subprocess.call([sys.executable, '-u', __file__, *arg], env=env, cwd=ROOT,
                                        stdout=log, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(max_workers=limit) as pool:
        codes = list(pool.map(run, jobs))
    failed = [(job, code) for job, code in codes if code]
    if failed:
        raise RuntimeError(f'{stage} workers failed: {failed}')


def run_ct_stage(c, x):
    status = HERE / 'status.json'
    dump(status, dict(stage=3, state='running', stage1='complete', stage2='complete'))
    folder = HERE / '03_CT生存模型对比' / 'runs'
    jobs = [['classic', name, str(f)] for name in CLASSIC for f in FOLDS
            if not (folder / name / f'fold_{f}/completed.json').is_file()]
    if jobs:
        workers(jobs, '03_classic', 8)
    ct_summary(c, x)
    dump(status, dict(stage=3, state='completed', stage1='complete', stage2='complete', stage3='complete',
                      modality_models=4, fusion_models=7, ct_models=7, folds=5))


def supervise():
    c, x, _ = inputs()
    status = HERE / 'status.json'
    try:
        dump(status, dict(stage=1, state='running'))
        modalities(c)
        dump(status, dict(stage=2, state='running', stage1='complete'))
        workers([['fusion', name] for name in FUSION if name != 'Late Fusion'], '02_fusion', 6)
        rows = []
        for name in FUSION:
            if name == 'Late Fusion':
                rows.extend(late_fusion(c))
                continue
            for fold in FOLDS:
                out = HERE / '02_融合策略对比' / 'runs' / name / f'fold_{fold}'
                row = json.loads((out / 'completed.json').read_text())
                with np.load(out / 'predictions.npz') as pred:
                    verified = metrics(c, fold, pred['train'], pred['val'])
                np.testing.assert_allclose([verified[k] for k in METRICS], [row[k] for k in METRICS],
                                           atol=1e-9, rtol=0)
                rows.append(row)
        report('02_融合策略对比', rows,
               '六个神经融合组共用 EAGLE Top25、Virchow2、病理 ABMIL、七组 CT Radiomics 编码宽度和 '
               '512→256→128→1 风险头。GPU 从头训练，仅使用 Cox，外层 Val C-index 选轮。'
               '双向 Co-Attention 采用两路交叉注意力。Bilinear 使用两个 16 维投影的外积并拼接病理。'
               'Late Fusion 使用同折两个基础单模态模型，在训练风险尺度上标准化后等权平均。'
               'Cross-Attention 保留本文教师的方向和注意力池化。')
        run_ct_stage(c, x)
    except Exception as exc:
        previous = json.loads(status.read_text()) if status.exists() else {}
        dump(status, dict(previous, state='failed', error=repr(exc)))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('launch', 'supervise', 'fusion', 'classic', 'modalities', 'resume-ct'))
    parser.add_argument('method', nargs='?')
    parser.add_argument('fold', nargs='?', type=int, choices=FOLDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.task == 'launch':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required')
        logs = HERE / 'logs'
        logs.mkdir(exist_ok=True)
        with (HERE / 'launch.lock').open('x'):
            pass
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg')
        with (logs / 'supervisor.log').open('w') as log:
            job = subprocess.Popen([sys.executable, '-u', __file__, 'supervise'], env=env, cwd=ROOT,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        print('Supervisor PID', job.pid, flush=True)
    elif args.task == 'supervise':
        supervise()
    else:
        c, x, cfg = inputs()
        if args.task == 'fusion':
            gpu_fusion(args.method, c, x, cfg)
        elif args.task == 'classic':
            fit_classic(args.method, c, x, args.fold)
        elif args.task == 'resume-ct':
            status = HERE / 'status.json'
            previous = json.loads(status.read_text())
            assert previous['stage1'] == previous['stage2'] == 'complete'
            try:
                run_ct_stage(c, x)
            except Exception as exc:
                dump(status, dict(stage=3, state='failed', stage1='complete', stage2='complete', error=repr(exc)))
                raise
        else:
            modalities(c)


if __name__ == '__main__':
    main()
