"""CT Radiomics + DeepSurv-style MLP + Cox loss on the saved five folds."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from cox_utils import evaluate_survival
from ct_train import train_ct
from dataset import RadiomicsDataset, RadiomicsPaDataset, build_dataloader, cv_splits, load_radiomics_cohort, load_radiomics_features, radiomics_feature_groups
from model.radiomics import DeepSurv, RadiomicsTeacher
from utils import save_cv_results, seed_everything


def check_output_dirs(results_root, checkpoint_root):
    results, checkpoints = Path(results_root).resolve(), Path(checkpoint_root).resolve()
    if results == checkpoints or results in checkpoints.parents or checkpoints in results.parents:
        raise ValueError('Results and checkpoints must be separate directories')
    for path in (results, checkpoints):
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f'Refusing to overwrite existing outputs: {path}')


def load_training_risks(path, training):
    """Read frozen fused risks in eval mode, restricted to this fold's training IDs."""
    saved = pd.read_csv(path, dtype={'case_id': str}).set_index('case_id', verify_integrity=True)
    if set(saved.index) != set(training.case_id):
        raise ValueError(f'Teacher training patients differ at {path}')
    saved = saved.loc[training.case_id]
    if (not np.array_equal(saved['dfs.status'], training.event)
            or not np.allclose(saved['dfs.month'], training.time, rtol=1e-6, atol=1e-6)
            or not np.isfinite(saved.risk_score).all()):
        raise ValueError(f'Teacher labels or risks invalid at {path}')
    return saved.risk_score.to_dict()


def fit_folds(cohort, features, results_root, checkpoint_root, args, device, run_config=None):
    check_output_dirs(results_root, checkpoint_root)
    if len(features) != len(cohort) or not features.index.equals(cohort.index):
        raise ValueError('Feature rows must match cohort rows in exactly the same order')
    if (set(cohort.split) != set(range(5)) or cohort.case_id.duplicated().any()
            or cohort.pa_id.duplicated().any() or cohort.ct_id.duplicated().any()):
        raise ValueError('Require five saved folds and one row per independent patient')
    teacher_results = getattr(args, 'teacher_results', None)
    fold_targets = {}
    if teacher_results:
        for fold, (train_idx, _) in enumerate(cv_splits(cohort)):
            path = Path(teacher_results) / f'fold_{fold}/train_predictions.csv'
            fold_targets[fold] = load_training_risks(path, cohort.iloc[train_idx])
    results_root, checkpoint_root = Path(results_root), Path(checkpoint_root)
    results_root.mkdir(parents=True, exist_ok=True); checkpoint_root.mkdir(parents=True, exist_ok=True)
    if run_config is not None:
        (results_root / 'run_config.yaml').write_text(yaml.safe_dump(run_config, allow_unicode=True))
    teacher = hasattr(args, 'fusion_type')
    print(f'Model: {"RadiomicsTeacher" if teacher else "DeepSurv"} | Device: {device} | Epochs: {args.num_epochs} | Batch: {args.batch_size} | '
          f'LR: {args.lr:g} | Weight Decay: {args.weight_decay:g} | Dropout: {args.dropout}', flush=True)
    ct_architecture = 'group tokens x 256' if teacher and args.fusion_type == 'crossattention' else ('256' if teacher else '128 -> 64 -> 1')
    print(f'CT input: {features.shape[1]} -> {ct_architecture} | '
          f'Patience: {args.patience} | Seed: {args.seed}', flush=True)
    rows, oof = [], []
    for fold, (train_idx, val_idx) in enumerate(cv_splits(cohort)):
        print(f'\nFold {fold} | Train {len(train_idx)} | Val {len(val_idx)}', flush=True)
        seed_everything(args.seed)
        data = (RadiomicsPaDataset if teacher else RadiomicsDataset)(cohort, features, train_idx)
        train_loader = build_dataloader(data, train_idx, batch_size=1 if teacher else args.batch_size, shuffle=True,
                                        num_workers=0, merge_tail=not teacher, pin_memory=device.type == 'cuda')
        train_eval_loader = build_dataloader(data, train_idx, batch_size=args.batch_size, num_workers=0)
        val_loader = build_dataloader(data, val_idx, batch_size=args.batch_size, num_workers=0)
        destination, checkpoint = results_root / f'fold_{fold}', checkpoint_root / f'fold_{fold}'
        destination.mkdir(); checkpoint.mkdir()
        input_dim = data.features.shape[1]
        joblib.dump(data.preprocessor, checkpoint / 'preprocessor.joblib')
        (checkpoint / 'feature_names.json').write_text(json.dumps(features.columns.tolist(), indent=2))
        model_config = dict(input_dim=input_dim, dropout=args.dropout)
        if teacher:
            model_config.update(fusion_type=args.fusion_type, pa_l2_normalize=args.pa_l2_normalize)
            model_config['pa_model'] = getattr(args, 'pa_model', 'abmil')
            if getattr(args, 'alignment_weight', 0.) > 0:
                model_config['alignment_topk'] = args.alignment_topk
            if args.fusion_type == 'crossattention':
                model_config['feature_groups'] = radiomics_feature_groups(features.columns.tolist(), args.radiomics_grouping)
        (checkpoint / 'model_config.yaml').write_text(yaml.safe_dump(model_config, sort_keys=False))
        model = (RadiomicsTeacher(**model_config) if teacher else DeepSurv(**model_config)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        # Vector inputs use the unchanged CT main-flow training/evaluation protocol.
        if teacher:
            from pact_train import train_pact
            model = train_pact(model, train_loader, val_loader, optimizer, args, device, fold, checkpoint)
        else:
            model = train_ct(model, train_loader, val_loader, optimizer, args, device, fold, checkpoint,
                             **({'teacher_risks': fold_targets[fold]} if teacher_results else {}))
        metrics = evaluate_survival(model, train_eval_loader, val_loader, device, save_dir=destination)
        print(f'Fold {fold} | Train Loss: {metrics["train_loss"]:.4f} | Train C-index: {metrics["train_cindex"]:.4f} | '
              f'Val Loss: {metrics["val_loss"]:.4f} | Val C-index: {metrics["val_cindex"]:.4f}', flush=True)
        rows.append(dict(fold=fold, n_features=input_dim, **metrics))
        oof.append(pd.read_csv(destination / 'val_predictions.csv', dtype={'case_id': str}).assign(fold=fold))
    pd.concat(oof).to_csv(results_root / 'oof_predictions.csv', index=False)
    save_cv_results(rows, results_root)
    summary = pd.DataFrame(rows)
    for key in ('gap', 'auc_36m', 'auc_60m'):
        print(f'  {key}: {summary[key].mean(skipna=False):.4f} ± {summary[key].std(skipna=False):.4f}')


def main(teacher=False):
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Joint EAGLE Top25 / Radiomics teacher; fused Cox loss.' if teacher else __doc__)
    parser.add_argument('--cohort_csv', default=str(base / 'data/eagle/top25/all_label_roi64.csv'))
    parser.add_argument('--feature_file', default='/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
    parser.add_argument('--num_epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=.25)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--results_root', default=None)
    parser.add_argument('--checkpoint_root', default=None)
    if teacher:
        parser.add_argument('--pa_model', choices=['abmil', 'gabmil'], default='abmil')
        parser.add_argument('--fusion_type', choices=['concat', 'bilinear', 'gated', 'weighted', 'crossattention'], default='concat')
        parser.add_argument('--radiomics_grouping', choices=['class', 'source'], default='class')
        parser.add_argument('--pa_l2_normalize', type=int, choices=[0, 1], default=0)
        parser.add_argument('--alignment_weight', type=float, default=0.)
        parser.add_argument('--alignment_topk', type=int, default=2)
    else:
        parser.add_argument('--teacher_results', help='Distill from a completed v7 Radiomics teacher run')
        parser.add_argument('--alpha_kd', type=float, default=None)
        parser.add_argument('--kd_temperature', type=float, default=1.)
        parser.add_argument('--distill_mode', choices=['listwise_kd', 'mse'], default='listwise_kd')
        parser.add_argument('--kd_only', action='store_true', help='Omit the direct Cox term during distillation')
    args = parser.parse_args()
    teacher_results = getattr(args, 'teacher_results', None)
    if not teacher and (not np.isfinite(args.kd_temperature) or args.kd_temperature <= 0):
        parser.error('--kd_temperature must be positive and finite')
    if not teacher and args.kd_temperature != 1. and (not teacher_results or args.distill_mode != 'listwise_kd'):
        parser.error('Nondefault KD temperature requires a listwise_kd student')
    if teacher_results:
        args.alpha_kd = 5.0 if args.alpha_kd is None else args.alpha_kd
        if not np.isfinite(args.alpha_kd) or args.alpha_kd <= 0:
            parser.error('--alpha_kd must be positive and finite')
    elif not teacher:
        if args.alpha_kd is not None or args.kd_only:
            parser.error('--alpha_kd and --kd_only require --teacher_results')
        del args.alpha_kd, args.teacher_results, args.kd_only, args.distill_mode
    if (args.num_epochs < 1 or args.batch_size < 2
            or not np.isfinite(args.lr) or args.lr <= 0 or not np.isfinite(args.weight_decay) or args.weight_decay < 0
            or not 0 <= args.dropout < 1 or args.patience < 0):
        parser.error('Invalid settings; batch_size >= 2, patience=0 disables early stopping')
    tag = (f'radiomics_deepsurv_dropout{args.dropout:g}_epochs{args.num_epochs}'
           f'_bs{args.batch_size}_lr{args.lr:g}_wd{args.weight_decay:g}')
    if teacher:
        if (not np.isfinite(args.alignment_weight) or args.alignment_weight < 0
                or args.alignment_topk < 1 or (args.alignment_weight > 0 and args.fusion_type != 'crossattention')):
            parser.error('Alignment requires nonnegative finite weight, positive topk and crossattention')
        args.pa_l2_normalize = bool(args.pa_l2_normalize)
        args.cox_batch_size, args.lambda_ct, args.lambda_pa = args.batch_size, 0., 0.
        tag = f'eagle_top25_radiomics_{args.fusion_type}_pal2{int(args.pa_l2_normalize)}_dropout{args.dropout:g}_epochs{args.num_epochs}_coxbs{args.batch_size}_lr{args.lr:g}_wd{args.weight_decay:g}'
        if args.fusion_type == 'crossattention':
            tag = tag.replace('crossattention_', f'crossattention_{args.radiomics_grouping}_')
        else:
            del args.radiomics_grouping
        if args.pa_model != 'abmil':
            tag = tag.replace('eagle_top25_', f'eagle_top25_{args.pa_model}_', 1)
        if args.alignment_weight > 0:
            tag += f'_pamtalignk{args.alignment_topk}_w{args.alignment_weight:g}'
    category = 'pact_radiomics' if teacher else 'ct_radiomics'
    if teacher_results:
        category = 'ct_student_radiomics'
        tag = f'{Path(teacher_results).name}_{tag}_{args.distill_mode}_akd{args.alpha_kd:g}'
        if args.distill_mode == 'listwise_kd':
            tag += f'_t{args.kd_temperature:g}'
        if args.kd_only:
            tag += '_kdonly'
    args.results_root = args.results_root or str(base / 'results/pact_v7' / category / tag)
    args.checkpoint_root = args.checkpoint_root or str(base / 'checkpoints/pact_v7' / category / tag)
    check_output_dirs(args.results_root, args.checkpoint_root)
    cohort = load_radiomics_cohort(args.cohort_csv)
    print(f'Cohort: {len(cohort)} patients | Events: {int(cohort.event.sum())} | Saved folds 0..4', flush=True)
    features = load_radiomics_features(args.feature_file, cohort)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else
                          ('cpu' if args.device == 'auto' else args.device))
    config = dict(vars(args), model='radiomics_teacher' if teacher else 'deepsurv',
                  hidden_dims=[256] if teacher else [128, 64], survival_loss='cox',
                  n_patients=len(cohort), n_events=int(cohort.event.sum()),
                  n_features=features.shape[1], cohort_sha256=hashlib.sha256(Path(args.cohort_csv).read_bytes()).hexdigest(),
                  feature_sha256=hashlib.sha256(Path(args.feature_file).read_bytes()).hexdigest(),
                  versions={name: version(name) for name in ('numpy', 'torch', 'scikit-learn',
                                                            'scikit-survival', 'pandas', 'joblib')},
                  protocol='saved five-fold CV; validation C-index selects checkpoint; not nested CV',
                  validation_note='Prefiltered whole-CT-cohort X; exploratory evaluation; train-only Z-score',
                  official_source='https://github.com/jaredleekatzman/DeepSurv/blob/master/deepsurv/deep_surv.py',
                  adaptation='PyTorch; Adam; mini-batches/merged tail; Breslow ties; validation C-index selection',
                  intensity_note='No extra clipping or normalization; upstream HU provenance is unknown')
    if teacher:
        config.update(pa_model=args.pa_model, pa_input_dim=1280, pa_patches=25, fusion_dim=256,
                      loss='fused Cox only; branch Cox values are diagnostics, coefficient zero',
                      initialization='All trainable modules new; no downstream unimodal checkpoint',
                      fusion_input_l2=False)
        if args.fusion_type == 'crossattention':
            groups = radiomics_feature_groups(features.columns.tolist(), args.radiomics_grouping)
            if args.alignment_weight > 0 and args.alignment_topk > len(groups):
                parser.error('Alignment topk exceeds the number of CT groups')
            config.update(radiomics_groups=groups, feature_names=features.columns.tolist(),
                          attention_heads=1, attention_dropout=args.dropout,
                          attention_direction='pathology queries; Radiomics group keys and values',
                          attention_pool='learned attention over 25 cross-attention outputs')
            if args.alignment_weight > 0:
                config.update(loss='fused Cox + alignment_weight * PAMT alignment',
                              alignment_similarity='raw dot product; temperature=1',
                              alignment_target='per-query topK CT groups; unnormalized target sum=K',
                              alignment_location='projected PA queries and CT group tokens before MHA',
                              metric_loss='Val Loss and final losses remain fused Cox')
            print(f'Radiomics token groups: { {name: len(indices) for name, indices in groups.items()} }', flush=True)
        print(f'Teacher fusion: {args.fusion_type} | Pathology patch L2: {args.pa_l2_normalize} | '
              f'PA: 25 x 1280 -> {args.pa_model} -> 256', flush=True)
        print(f'Loss: fused Cox + {args.alignment_weight:g} * PAMT alignment; '
              'auxiliary branch Cox weights=0', flush=True)
    if teacher_results:
        source = Path(teacher_results)
        teacher_config = yaml.safe_load((source / 'run_config.yaml').read_text())
        if (teacher_config.get('model') != 'radiomics_teacher'
                or any(teacher_config.get(k) != config[k] for k in ('cohort_sha256', 'feature_sha256'))
                or json.loads((source / 'completed.json').read_text()).get('folds') != 5):
            raise ValueError('Expected completed Radiomics teacher with matching cohort and features')
        config.update(model='radiomics_student', distill_mode=args.distill_mode,
                      kd_temperature=args.kd_temperature if args.distill_mode == 'listwise_kd' else None,
                      kd_target='same-fold frozen teacher fused training log-risk, keyed by case_id',
                      initialization='new DeepSurv parameters')
        kd_name = 'pointwise MSE on raw log-risk' if args.distill_mode == 'mse' else f'listwise KD (T={args.kd_temperature:g}, T^2 scaling)'
        objective = ('' if args.kd_only else 'Cox + ') + f'{args.alpha_kd:g} * {kd_name}'
        config['training_objective'] = objective
        print(f'Radiomics student | teacher: {source.name} | {objective}', flush=True)
    fit_folds(cohort, features, args.results_root, args.checkpoint_root, args, device, run_config=config)
    Path(args.results_root, 'completed.json').write_text(json.dumps({'folds': 5, 'patients': len(cohort)}, indent=2))


if __name__ == '__main__':
    main()
