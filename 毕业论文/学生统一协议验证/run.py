"""Compare Cox and KD under the same v8 selection protocol, with inner-tuned RSF."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
import torch

HERE = Path(__file__).resolve().parent


def load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ct = load_script('nested_ct', HERE.parent / 'CT补充对比/run.py')
teacher = load_script('nested_teacher', HERE.parent / '教师融合验证/run.py')
from ct_radiomics_train import load_training_risks
from dataset import RadiomicsPaDataset
from loss import risk_set_listwise_kd

ARMS = ('Cox', 'KD-KL', 'RSF')
METRICS = ct.METRICS
LEAF = (3, 5, 10)


def endpoints(c, idx):
    return Surv.from_arrays(c.event.iloc[idx].to_numpy(bool), c.time.iloc[idx].to_numpy(np.float32))


def cindex(c, idx, risk):
    y = endpoints(c, idx)
    return float(concordance_index_censored(y['event'], y['time'], risk)[0])


def teacher_targets(c, features, groups, fold, fit, train):
    """Use FIT-only inner teacher selection and existing outer refit's Train predictions."""
    source = teacher.HERE / 'runs' / 'D' / f'fold_{fold}'
    archived = json.loads((source / 'completed.json').read_text())
    if archived['arm'] != 'D' or archived['roles'] != ct.roles_info(c, fold):
        raise ValueError('Archived outer teacher partition does not match')
    outer_file = source / 'train_predictions.csv'
    outer = load_training_risks(outer_file, c.iloc[train])

    subfit, substop = train_test_split(fit, test_size=.2, stratify=c.event.iloc[fit], random_state=123)
    if set(subfit) & set(substop) or set(subfit) | set(substop) != set(fit):
        raise ValueError('Invalid teacher subpartition')
    config = dict(variant='D', input_dim=413, feature_groups=groups, dropout=.25, pa_model='abmil')
    chosen = None
    for phase, indices in [('select', subfit), ('refit', fit)]:
        data = RadiomicsPaDataset(c, features, indices)
        ct.seed_everything(123)
        model = teacher.matched.MatchedTeacher(**config).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
        loader = teacher.load_batches(data, indices, train=True)
        if phase == 'select':
            best = -np.inf
            for epoch in range(1, 31):
                teacher.fit_epoch(model, loader, opt, True)
                score = teacher.inner_score(model, data, substop)
                if score > best:
                    best, chosen = score, epoch
                print(f'FIT-only teacher, fold {fold}, epoch {epoch}, subSTOP {score:.6f}', flush=True)
                if epoch - chosen >= 10:
                    break
        else:
            for _ in range(chosen):
                teacher.fit_epoch(model, loader, opt, True)
    inner = {}
    model.eval()
    with torch.inference_mode():
        for x, pa, _, _, ids in teacher.load_batches(data, fit):
            risks = model(x.cuda(), pa.cuda())[0].cpu().tolist()
            inner.update(zip(ids, risks, strict=True))
    if set(inner) != set(c.case_id.iloc[fit]) or not np.isfinite(list(inner.values())).all():
        raise ValueError('Invalid FIT-only teacher targets')
    meta = dict(teacher_fit_patients=len(subfit), teacher_substop_patients=len(substop),
                teacher_inner_selected_epoch=chosen, teacher_outer_selected_epoch=archived['selected_epoch'],
                outer_train_target_sha256=sha256(outer_file.read_bytes()).hexdigest())
    return inner, outer, meta


class Student(ct.FoldFit):
    def __init__(self, features, times, events, idx, cohort, targets=None):
        super().__init__('MLP-128', features, times, events, idx)
        self.targets = None
        if targets is not None:
            if set(targets) != set(cohort.case_id.iloc[idx]):
                raise ValueError('Targets must exactly match student training patients')
            raw = np.full(len(cohort), np.nan, dtype=np.float32)
            raw[idx] = [targets[key] for key in cohort.case_id.iloc[idx]]
            self.targets = torch.as_tensor(raw, device='cuda')

    def epoch(self):
        self.model.train()
        for idx in ct.batch_indices(self.train):
            risk = self.model(self.x[idx])
            t, e = self.time[idx], self.event[idx]
            loss = ct.cox_loss(risk, t, e)
            if self.targets is not None:
                loss = loss + 10 * risk_set_listwise_kd(risk, self.targets[idx], t, e, temperature=8.)
            if not loss.isfinite():
                raise FloatingPointError('Nonfinite student objective')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()


def student_predictions(arm, c, features, groups, fold, fit, stop, train, outer, out):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for students')
    meta = {}
    fit_target = train_target = None
    if arm == 'KD-KL':
        fit_target, train_target, meta = teacher_targets(c, features, groups, fold, fit, train)
    x = features.to_numpy()
    time = torch.as_tensor(c.time.to_numpy(), dtype=torch.float32, device='cuda')
    event = torch.as_tensor(c.event.to_numpy(bool), device='cuda')
    inner = Student(x, time, event, fit, c, fit_target)
    best, chosen = -np.inf, 0
    for epoch in range(1, 31):
        inner.epoch()
        score = cindex(c, stop, inner.predict(stop)[:, 0])
        if score > best:
            chosen, best = epoch, score
        print(arm, fold, 'inner', epoch, f'{score:.6f}', flush=True)
        if epoch - chosen >= 10:
            break
    final = Student(x, time, event, train, c, train_target)
    for _ in range(chosen):
        final.epoch()
    torch.save(final.model.state_dict(), out / 'best_model.pth')
    joblib.dump(final.scaler, out / 'preprocessor.joblib')
    meta.update(device='cuda', selected_epoch=chosen, stop_cindex=best,
                parameters=sum(p.numel() for p in final.model.parameters()))
    return final.predict(train)[:, 0], final.predict(outer)[:, 0], meta


def rsf_predictions(c, features, fit, stop, train, outer, out):
    x = features.to_numpy()
    scaler = StandardScaler().fit(x[fit])
    x_fit, x_stop = scaler.transform(x[fit]), scaler.transform(x[stop])
    rows = []
    for leaf in LEAF:
        model = RandomSurvivalForest(min_samples_leaf=leaf, random_state=123).fit(x_fit, endpoints(c, fit))
        score = cindex(c, stop, model.predict(x_stop))
        rows.append(dict(min_samples_leaf=leaf, stop_cindex=score))
    selected = max(rows, key=lambda row: row['stop_cindex'])
    pd.DataFrame(rows).to_csv(out / 'inner_selection.csv', index=False)
    scaler = StandardScaler().fit(x[train])
    model = RandomSurvivalForest(min_samples_leaf=selected['min_samples_leaf'], random_state=123)
    model.fit(scaler.transform(x[train]), endpoints(c, train))
    return (model.predict(scaler.transform(x[train])), model.predict(scaler.transform(x[outer])),
            dict(device='cpu', n_estimators=model.n_estimators, **selected))


def run_fold(arm, fold):
    c, x, groups = ct.inputs()
    fit, stop, train, outer = ct.partition(c, fold)
    out = HERE / 'runs' / arm / f'fold_{fold}'
    if (out / 'completed.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    if arm == 'RSF':
        tr_risk, val_risk, meta = rsf_predictions(c, x, fit, stop, train, outer, out)
    else:
        tr_risk, val_risk, meta = student_predictions(arm, c, x, groups, fold, fit, stop, train, outer, out)
    auc = cumulative_dynamic_auc(endpoints(c, train), endpoints(c, outer), val_risk, [36., 60.])[0]
    row = dict(arm=arm, fold=fold, train_cindex=cindex(c, train, tr_risk),
               val_cindex=cindex(c, outer, val_risk), auc_36m=float(auc[0]), auc_60m=float(auc[1]),
               **meta, roles=ct.roles_info(c, fold))
    for split, ids, scores in [('train', train, tr_risk), ('val', outer, val_risk)]:
        frame = c.iloc[ids][['case_id', 'time', 'event']].copy()
        frame['risk'] = scores
        frame.to_csv(out / f'{split}_predictions.csv', index=False)
    ct.dump(out / 'completed.json', row)


def report():
    data = pd.DataFrame([json.loads(p.read_text()) for p in HERE.glob('runs/*/fold_*/completed.json')])
    if set(data.arm) != set(ARMS) or any(sorted(g.fold.tolist()) != list(range(5)) for _, g in data.groupby('arm')):
        raise ValueError('Expected three complete five-fold experiments')
    for _, g in data.groupby('fold'):
        assert len({role['roles_sha256'] for role in g.roles}) == 1
    data = data.sort_values(['arm', 'fold'])
    data.drop(columns='roles').to_csv(HERE / 'fold_metrics.csv', index=False)
    group = data.groupby('arm')[METRICS]
    mean, sd = group.mean(), group.std(ddof=1)
    mean.add_suffix('_mean').join(sd.add_suffix('_sd')).reindex(ARMS).to_csv(HERE / 'summary.csv')
    pivot = data.pivot(index='fold', columns='arm')
    paired = []
    for control in ('Cox', 'RSF'):
        for metric in METRICS:
            delta = pivot[metric]['KD-KL'] - pivot[metric][control]
            paired.append(dict(control=control, metric=metric,
                               **{f'fold_{f}': v for f, v in delta.items()},
                               mean_delta=delta.mean(), sd_delta=delta.std(ddof=1), wins=int(delta.gt(0).sum())))
    contrasts = pd.DataFrame(paired)
    contrasts.to_csv(HERE / 'paired.csv', index=False)
    table = pd.DataFrame({k: [f'{m:.4f} ± {s:.4f}' for m,s in zip(mean[k], sd[k], strict=True)]
                          for k in METRICS}, index=mean.index)
    rsf = data.loc[data.arm.eq('RSF'), ['fold', 'min_samples_leaf', 'stop_cindex']]
    rsf = rsf.astype({'min_samples_leaf': 'int64'})
    (HERE / 'report.md').write_text(
        '# 统一内层选轮的 CT 学生对照\n\n'
        '沿用 v8 外层五折、413 维输入、同一 61,313 参数 MLP、随机种子 123 和 Adam 设置。'
        '两组学生均在外层训练折的 FIT/STOP 上选轮，再在完整外层训练折从头拟合。'
        'KD 使用原始风险、温度 8、权重 10。'
        '学生选轮时的教师仅用学生 FIT 拟合，其训练轮次由 FIT 再划分的子折决定。'
        '外层学生训练复用此前内层选轮的完整教师同折训练风险。'
        'RSF 在同一 FIT/STOP 上选择叶节点下限 3、5 或 10，固定 100 棵树和种子 123，随后重拟合。'
        '外层验证仅用于最终评估。表中为五折均值 ± 样本标准差。\n\n'
        + table.reindex(ARMS).to_markdown()
        + '\n\n## RSF 折内选参\n\n'
        + rsf.to_markdown(index=False, floatfmt='.4f')
        + '\n\n## KD-KL 减去各对照的同折差值\n\n'
        + contrasts.to_markdown(index=False, floatfmt='.4f')
        + '\n\n差值为同一外层折的指标之差。五折训练数据相互重叠，表内差值用于描述观察结果。\n',
        encoding='utf-8'
    )


def worker(arm, fold):
    logs = HERE / 'logs'
    logs.mkdir(exist_ok=True)
    with (logs / f'{arm}_{fold}.log').open('a') as log:
        subprocess.run([sys.executable, '-u', __file__, '--arm', arm, '--fold', str(fold)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.arm:
        run_fold(args.arm, args.fold)
    else:
        if not args.report_only:
            jobs = [(arm, fold) for fold in range(5) for arm in ('KD-KL', 'Cox', 'RSF')]
            with ThreadPoolExecutor(max_workers=5) as pool:
                list(pool.map(lambda job: worker(*job), jobs))
        report()
