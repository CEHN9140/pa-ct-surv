"""Run and audit the fixed Test65 CT student grid on CUDA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
TEACHER = HERE.parent / '03_病理CT教师/结果'
ORIGINAL = ROOT / 'tests/65_token_concat_max_pamt/results/k4_w0.1'
GRID = {f'w{w:g}_t{t}': (w, t) for w, t in product((.1, .5, 1, 5, 10, 20), (2, 4, 8))}
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def inputs():
    import yaml
    from dataset import load_radiomics_cohort, load_radiomics_features
    teacher = yaml.safe_load((TEACHER / 'run_config.yaml').read_text())
    assert teacher['source_arm'] == 'k4_w0.1'
    assert teacher['alignment_topk'] == 4 and teacher['alignment_weight'] == .1
    assert json.loads((TEACHER / 'completed.json').read_text())['folds'] == 5
    assert sha(Path(teacher['cohort_csv'])) == teacher['cohort_sha256']
    assert sha(Path(teacher['feature_file'])) == teacher['feature_sha256']
    cohort = load_radiomics_cohort(teacher['cohort_csv'])
    features = load_radiomics_features(teacher['feature_file'], cohort)
    assert len(cohort) == 721 and cohort.event.sum() == 251 and features.shape == (721, 413)
    return teacher, cohort, features


def teacher_targets(cohort):
    from ct_radiomics_train import load_training_risks
    hashes = {}
    for fold in range(5):
        relative = Path(f'fold_{fold}/train_predictions.csv')
        path = TEACHER / relative
        digest = sha(path)
        assert digest == sha(ORIGINAL / relative)
        load_training_risks(path, cohort.loc[cohort.split.ne(fold)])
        hashes[str(relative)] = digest
    return hashes


def worker(name):
    import torch
    from ct_radiomics_train import fit_folds
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    teacher, cohort, features = inputs()
    manifest = json.loads((HERE / 'experiment.json').read_text())
    assert teacher_targets(cohort) == manifest['teacher_target_sha256']
    weight, temperature = GRID[name]
    config = {key: teacher[key] for key in (
        'seed', 'lr', 'weight_decay', 'dropout', 'num_epochs', 'patience', 'batch_size',
        'survival_loss', 'cohort_csv', 'feature_file', 'cohort_sha256', 'feature_sha256')}
    assert config['batch_size'] == teacher['cox_batch_size'] == 32
    config.update(device='cuda', gpu=torch.cuda.get_device_name(), teacher='Test65 k4_w0.1',
                  teacher_results=str(TEACHER), target_sha256=manifest['teacher_target_sha256'],
                  alpha_kd=weight, kd_temperature=temperature, distill_mode='listwise_kd', kd_only=False,
                  model='radiomics_student', hidden_dims=[128, 64], n_features=413,
                  selection='first best Outer Val C-index; exploratory')
    result = HERE / 'results' / name
    print(f"START {name} on {config['gpu']} | five folds", flush=True)
    fit_folds(cohort, features, result, HERE / 'checkpoints' / name,
              SimpleNamespace(**config), torch.device('cuda'), run_config=config)
    assert teacher_targets(cohort) == manifest['teacher_target_sha256']
    write_json(result / 'completed.json', dict(folds=5, patients=len(cohort), device='cuda'))


def summarize():
    import numpy as np
    import pandas as pd
    from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
    from sksurv.util import Surv
    from visualization.survival_plots import read_predictions
    _, cohort, _ = inputs()
    manifest = json.loads((HERE / 'experiment.json').read_text())
    assert teacher_targets(cohort) == manifest['teacher_target_sha256']
    rows = []
    for name, (weight, temperature) in GRID.items():
        folder = HERE / 'results' / name
        assert json.loads((folder / 'completed.json').read_text())['folds'] == 5
        stored = pd.read_csv(folder / 'metrics.csv', dtype={'fold': str}).set_index('fold')
        for fold in range(5):
            predictions, targets = {}, {}
            rec = dict(config=name, kd_weight=weight, temperature=temperature, fold=fold)
            for split, mask in [('train', cohort.split.ne(fold)), ('val', cohort.split.eq(fold))]:
                frame = read_predictions(folder / f'fold_{fold}/{split}_predictions.csv')
                expected = cohort.loc[mask].set_index('case_id')
                assert set(frame.case_id) == set(expected.index)
                aligned = expected.loc[frame.case_id]
                times = frame['dfs.month'].to_numpy(np.float32)
                events = frame['dfs.status'].to_numpy(bool)
                np.testing.assert_array_equal(times, aligned.time.to_numpy(np.float32))
                np.testing.assert_array_equal(events, aligned.event.to_numpy(bool))
                predictions[split] = frame.risk_score.to_numpy()
                targets[split] = Surv.from_arrays(events, times)
                rec[f'{split}_cindex'] = concordance_index_censored(events, times, predictions[split])[0]
            for month in (36, 60):
                rec[f'auc_{month}m'] = cumulative_dynamic_auc(
                    targets['train'], targets['val'], predictions['val'], [month])[0][0]
            np.testing.assert_allclose([rec[k] for k in METRICS], stored.loc[str(fold), METRICS].astype(float),
                                       atol=1e-9, rtol=0)
            rows.append(rec)
    folds = pd.DataFrame(rows)
    folds.to_csv(HERE / 'fold_metrics.csv', index=False)
    summary = folds.groupby(['config', 'kd_weight', 'temperature'])[METRICS].mean().reset_index()
    summary = summary.sort_values(['val_cindex', 'auc_36m', 'auc_60m'], ascending=False)
    summary.to_csv(HERE / 'summary.csv', index=False)
    write_json(HERE / 'verification.json', dict(configurations=len(summary), folds=len(folds),
               prediction_sets_checked=2 * len(folds), targets_unchanged=True))
    (HERE / 'report.md').write_text('# Test65 学生参数搜索\n\n' +
        summary.to_markdown(index=False, floatfmt='.4f') +
        '\n\n按五折平均 Val C-index 排序，并列时依次查看 36 月和 60 月 AUC。'
        '外层验证集同时用于选轮和探索性参数比较，表中排名需在独立评估中复核。\n')


def supervise(workers):
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    (HERE / 'logs').mkdir(exist_ok=True)
    write_json(HERE / 'status.json', dict(state='training', configurations=len(GRID), workers=workers))

    def run(name):
        result = HERE / 'results' / name
        if (result / 'completed.json').is_file():
            return name, 0
        with (HERE / 'logs' / f'{name}.log').open('w') as log:
            return name, subprocess.call([sys.executable, '-u', __file__, '--worker', name],
                                         cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = dict(pool.map(run, GRID))
    write_json(HERE / 'status.json', dict(state='failed' if any(codes.values()) else 'auditing', exit_codes=codes))
    if any(codes.values()):
        raise SystemExit(1)
    try:
        summarize()
    except Exception:
        write_json(HERE / 'status.json', dict(state='audit_failed', exit_codes=codes))
        raise
    write_json(HERE / 'status.json', dict(state='completed', exit_codes=codes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', choices=GRID)
    parser.add_argument('--supervise', action='store_true')
    parser.add_argument('--parallel', type=int, default=9, choices=range(1, 19))
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.supervise:
        return supervise(args.parallel)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    teacher, cohort, _ = inputs()
    hashes = teacher_targets(cohort)
    (HERE / 'logs').mkdir(exist_ok=True)
    with (HERE / 'launch.lock').open('x') as lock:
        lock.write('Test65 student grid\n')
    write_json(HERE / 'experiment.json', dict(teacher='Test65 k4_w0.1', configurations=GRID,
               folds=5, teacher_target_sha256=hashes, cuda_device=torch.cuda.get_device_name(),
               parallel_workers=args.parallel, feature_sha256=teacher['feature_sha256'],
               selection='Outer Val checkpoint and exploratory grid ranking'))
    with (HERE / 'logs/supervisor.log').open('w') as log:
        job = subprocess.Popen([sys.executable, '-u', __file__, '--supervise', '--parallel', str(args.parallel)],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(f'GPU supervisor PID {job.pid}', flush=True)


if __name__ == '__main__':
    main()
