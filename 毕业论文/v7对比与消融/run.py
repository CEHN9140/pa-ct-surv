"""Complete missing thesis comparisons on the original Pact v7 folds."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
ROOT = THESIS.parent
V7 = ROOT / 'results/pact_v7'
COHORT = ROOT / 'data/eagle/top25/all_label_roi64.csv'
FEATURES = Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
BASE_TAG = 'eagle_top25_radiomics_{}_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4'
CROSS = V7 / 'pact_radiomics' / BASE_TAG.format('crossattention_class')
TEACHER = CROSS.with_name(CROSS.name + '_pamtalignk7_w0.1')
STUDENT = V7 / 'ct_student_radiomics/pamt_k7_w0.1_kd_grid/runs/w10_t4'
PA = V7 / 'pathology/eagle_top25_virchow2_cls_raw_cv5_roi64_abmil_cox_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4'
RESNET = V7 / 'ct/roi64_resnet18_dropout0.25_epochs30_bs32_lr1e-4_blr1e-5_wd5e-4'
ARCHIVE = THESIS / '第三章对比实验/Comparison_V2/03_CT生存模型对比/扩展对比'
CLASSIC = ('Elastic-Net Cox', 'GBSA', 'RSF')
IMAGE = ('3D DenseNet-121 + Cox', '3D MobileNetV2 + Cox')
TABULAR = ('PC-Hazard', 'DeepHit')
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']
FUSIONS = {'Concatenation': 'concat', 'Weighted Fusion': 'weighted', 'Gated Fusion': 'gated',
           'Bilinear Fusion': 'bilinear', 'Cross-Attention': 'crossattention_class'}
sys.path.insert(0, str(ROOT))
from dataset import cv_fold_indices, load_radiomics_cohort, load_radiomics_features


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs():
    config = yaml.safe_load((CROSS / 'run_config.yaml').read_text())
    for path, key in ((COHORT, 'cohort_sha256'), (FEATURES, 'feature_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest() != config[key]:
            raise ValueError(f'Input differs from the archived v7 teacher: {path}')
    cohort = load_radiomics_cohort(COHORT)
    features = load_radiomics_features(FEATURES, cohort)
    assert features.shape == (721, 413) and int(cohort.event.sum()) == 251
    return cohort, features, config


def result(arm, fold=None):
    path = HERE / 'runs' / arm
    return path if fold is None else path / f'fold_{fold}'


def read_aligned(folder, cohort, indices, split, id_column='ct_id'):
    frame = pd.read_csv(folder / f'{split}_predictions.csv', dtype={'case_id': str, 'ct_id': str})
    key = 'case_id' if 'case_id' in frame else 'ct_id'
    expected = cohort.iloc[indices]
    if not frame[key].is_unique or set(frame[key]) != set(expected[id_column]):
        raise ValueError(f'V7 fold IDs do not match: {folder} {split}')
    frame = frame.set_index(key).loc[expected[id_column]].reset_index()
    event = 'dfs.status' if 'dfs.status' in frame else 'event'
    time = 'dfs.month' if 'dfs.month' in frame else 'time'
    np.testing.assert_array_equal(frame[event], expected.event)
    np.testing.assert_array_equal(frame[time].astype('float32'), expected.time.astype('float32'))
    return frame


def audit_path(path, cohort, id_column='ct_id'):
    for fold in range(5):
        for split, indices in zip(('train', 'val'), cv_fold_indices(cohort, fold), strict=True):
            read_aligned(path / f'fold_{fold}', cohort, indices, split, id_column)


def run_student(arm):
    import ct_radiomics_train as driver
    teacher = {'KD no PAMT': CROSS, 'KD uniform': result('Uniform teacher')}.get(arm)
    args = ['--device', 'cuda', '--cohort_csv', str(COHORT), '--feature_file', str(FEATURES),
            '--lr', '1e-3', '--batch_size', '32', '--seed', '123',
            '--results_root', str(result(arm)), '--checkpoint_root', str(HERE / 'checkpoints' / arm)]
    if teacher is not None:
        args += ['--teacher_results', str(teacher), '--alpha_kd', '10', '--kd_temperature', '4',
                 '--distill_mode', 'listwise_kd']
    sys.argv = [sys.argv[0], *args]
    driver.main()


def run_uniform():
    import ct_radiomics_train as driver

    module = load('v7_uniform_controls', ROOT / 'tests/58_teacher_information_path/models.py')

    class UniformTeacher(module.MatchedTeacher):
        def __init__(self, **kwargs):
            super().__init__(variant='B', **kwargs)

    driver.RadiomicsTeacher = UniformTeacher
    sys.argv = [sys.argv[0], '--device', 'cuda', '--cohort_csv', str(COHORT),
                '--feature_file', str(FEATURES), '--fusion_type', 'crossattention',
                '--radiomics_grouping', 'class', '--pa_model', 'abmil', '--pa_l2_normalize', '0',
                '--alignment_weight', '0', '--results_root', str(result('Uniform teacher')),
                '--checkpoint_root', str(HERE / 'checkpoints/Uniform teacher')]
    driver.main(teacher=True)
    config_path = result('Uniform teacher') / 'run_config.yaml'
    config = yaml.safe_load(config_path.read_text())
    config.update(fusion_type='uniform_ct_tokens', attention_direction='uniform CT value aggregation',
                  attention_pool='mean of projected CT values', attention_heads=0, attention_dropout=0.,
                  model_implementation='tests/58_teacher_information_path/models.py:MatchedTeacher variant B')
    config_path.write_text(yaml.safe_dump(config))


def expansion():
    sys.path.insert(0, str(ARCHIVE))
    module = load('v7_ct_expansion', ARCHIVE / 'run.py')
    module.HERE = HERE
    module.v1.inputs = inputs
    # Preserve the expanded implementations while directing all artifacts here.
    return module


def run_pc(fold):
    module = load('v7_pc_driver', THESIS / '统一外层选模对比/ct.py')
    module.HERE = HERE
    module.supplement.inputs = inputs
    module.fit(fold)


def run_classic(arm, fold):
    exp = expansion()
    import run as comparison
    cohort, features, _ = inputs()
    train, val, t, e, tv, ev = comparison.cv(cohort, fold)
    raw = comparison.cuda(features.to_numpy(), torch.float64)
    mean = raw[train].mean(0)
    std = raw[train].std(0, correction=0)
    scale = torch.where(std > 0, std, 1.)
    a, b = (raw[train] - mean) / scale, (raw[val] - mean) / scale
    if arm == 'Elastic-Net Cox':
        # Fixed training-derived alpha at the 15th point on the old 30-point path.
        params, state = next(islice(comparison.proximal_path(a, t, e, (.5,)), 14, None))
    else:
        a, b = a.float(), b.float()
        if arm == 'RSF':
            params, state = next(comparison.forest_candidates(a, t, e, 123))
            assert params == {'trees': 100, 'min_samples_leaf': 3}
        else:
            from cuda_survival import Cox, grow_tree, pack

            params = {'trees': 100, 'learning_rate': .1, 'depth': 2}
            cox = Cox(a, t, e)
            sample = torch.arange(len(a), device=a.device)
            generator = torch.Generator(device=a.device).manual_seed(123)
            risk = a.new_zeros(len(a))
            trees = []
            for _ in range(params['trees']):
                _, gradient = cox.loss_gradient(risk)
                tree, fitted = grow_tree(cox.x, sample, 1, params['depth'], generator, residual=-gradient)
                risk += params['learning_rate'] * fitted
                trees.append(tree)
            state = pack(trees, params['learning_rate'])
    folder = result(arm, fold)
    folder.mkdir(parents=True, exist_ok=True)
    package = folder / 'pipeline.pt'
    torch.save(dict(mean=mean.cpu(), scale=scale.cpu(), model=state), package)
    rt, rv = [comparison.predict(state, data).double() for data in (a, b)]
    np.savez_compressed(folder / 'predictions.npz', train=rt.cpu().numpy(), val=rv.cpu().numpy())
    count = int(torch.count_nonzero(state['weight'])) if state['kind'] == 'linear' else state['node_count']
    exp.v1.dump(folder / 'completed.json', dict(model=arm, fold=fold, device='cuda',
        parameters=params, complexity_count=count, package_mb=package.stat().st_size / 1e6,
        **comparison.metrics(t, e, tv, ev, rt, rv)))


def run_one(arm, fold):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for all new fits')
    if (result(arm, fold) / 'completed.json').is_file():
        return
    from visualization import survival_plots
    survival_plots.plot_km = lambda *_: None
    if arm in CLASSIC:
        run_classic(arm, fold)
    elif arm == 'PC-Hazard':
        run_pc(fold)
    elif arm in IMAGE or arm == 'DeepHit':
        expansion().fit(arm, fold)
    elif arm == 'Uniform teacher':
        run_uniform()
    else:
        run_student(arm)


def worker(arm, fold=None):
    log = HERE / 'logs' / f'{arm}{"" if fold is None else f"_{fold}"}.log'
    command = [sys.executable, '-u', __file__, '--arm', arm]
    if fold is not None:
        command += ['--fold', str(fold)]
    with log.open('a') as stream:
        with subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT) as child:
            print(f'START {arm} {fold} pid={child.pid}', flush=True)
            code = child.wait()
    print(f'{"DONE" if code == 0 else "FAILED"} {arm} {fold} exit={code}', flush=True)
    return code == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm')
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--wait-existing', type=int, nargs='*', default=[])
    args = parser.parse_args()
    if args.arm:
        run_one(args.arm, args.fold)
        return
    for pid in args.wait_existing:
        stat = Path(f'/proc/{pid}/stat')
        while stat.exists():
            try:
                state = stat.read_text().rsplit(')', 1)[1].split()[0]
            except FileNotFoundError:
                break
            if state == 'Z':
                break
            time.sleep(2)
    from summarize import audit_reused, report
    cohort, _, _ = inputs()
    audit_reused(cohort)
    if not args.report_only:
        (HERE / 'logs').mkdir(exist_ok=True)
        # Schedule one image fit at a time to bound GPU memory use.
        def image_jobs():
            return [worker(arm, fold) for arm in IMAGE for fold in range(5)]

        jobs = [(arm, fold) for arm in (*TABULAR, *CLASSIC) for fold in range(5)]
        errors = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            images = pool.submit(image_jobs)
            uniform = pool.submit(worker, 'Uniform teacher')
            pending = {uniform: 'Uniform teacher', pool.submit(worker, 'DeepSurv'): 'DeepSurv',
                       pool.submit(worker, 'KD no PAMT'): 'KD no PAMT'}
            pending.update({pool.submit(worker, arm, fold): f'{arm} {fold}' for arm, fold in jobs})
            if uniform.result():
                pending[pool.submit(worker, 'KD uniform')] = 'KD uniform'
            for task in as_completed(pending):
                if not task.result():
                    errors.append(pending[task])
            if not all(images.result()):
                errors.append('3D models')
        if errors:
            raise RuntimeError(f'Jobs failed: {errors}')
    report(cohort)


if __name__ == '__main__':
    main()
