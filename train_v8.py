"""Ordinary five-fold v8 runs on the independently stored balanced cohort."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/pact_v8/eagle_top25'
UNI_TAG = 'trident_uni_raw_full_cv5_roi64_abmil_cox_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4'
TAGS = {
    'pact': 'eagle_top25_abmil_medicalnet_layer4kv512_crossattention_raw_dropout0.25_epochs30_coxbs32_lr1e-4_blr1e-5_wd5e-4',
    'pathology': 'eagle_top25_virchow2_cls_raw_cv5_roi64_abmil_cox_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4',
    'ct': 'roi64_resnet18_dropout0.25_epochs30_bs32_lr1e-4_blr1e-5_wd5e-4',
    'ct_radiomics': 'radiomics_deepsurv_dropout0.25_epochs30_bs32_lr1e-4_wd5e-4',
    'pact_radiomics': 'eagle_top25_radiomics_crossattention_class_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4',
}


def arguments(task, run_name, pathology_features='eagle_top25', l2_normalize=False, pa_model='abmil', alignment_weight=0.):
    data = ROOT / 'data/pact_v8/trident_uni' if pathology_features == 'trident_uni' else DATA
    feature_dim = '1024' if pathology_features == 'trident_uni' else '1280'
    results = ROOT / 'results/pact_v8' / task / run_name
    checkpoints = ROOT / 'checkpoints/pact_v8' / task / run_name
    common = ['--num_epochs', '30', '--patience', '10', '--lr', '1e-4',
              '--weight_decay', '5e-4', '--dropout', '.25', '--seed', '123',
              '--results_root', str(results), '--checkpoint_root', str(checkpoints)]
    if task == 'pathology':
        args = [*common, '--data_dir', str(data), '--ct_roi_size', '64',
                '--feature_dim', feature_dim, '--pa_model', pa_model, '--survival_loss', 'cox',
                '--cox_batch_size', '32', '--num_workers', '0']
    elif task == 'pact':
        args = [*common, '--data_dir', str(DATA), '--pa_model', pa_model,
                '--cox_batch_size', '32', '--ct_backbone_lr', '1e-5', '--num_workers', '8',
                '--ct_pretrained_path', str(ROOT / 'model/ct_pretrain/resnet_18_23dataset.pth')]
    elif task == 'ct':
        args = [*common, '--data_dir', str(DATA), '--ct_roi_size', '64',
                '--ct_model', 'resnet18', '--batch_size', '32', '--ct_backbone_lr', '1e-5',
                '--num_workers', '8', '--ct_pretrained_path',
                str(ROOT / 'model/ct_pretrain/resnet_18_23dataset.pth')]
    else:
        args = [*common, '--cohort_csv', str(DATA / 'all_label_roi64.csv'),
                '--batch_size', '32', '--device', 'cpu']
        if task == 'pact_radiomics':
            args += ['--fusion_type', 'crossattention', '--radiomics_grouping', 'class',
                     '--pa_l2_normalize', '0', '--pa_model', pa_model,
                     '--alignment_weight', str(alignment_weight), '--alignment_topk', '2']
    if l2_normalize:
        if task != 'pathology':
            raise ValueError('This L2 option is for pathology experiments')
        args.append('--l2_normalize')
    return results, checkpoints, args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TAGS, required=True)
    parser.add_argument('--run_name', help='Distinct output folder for a new run')
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--l2_normalize', action='store_true', help='Per-patch pathology L2 before ABMIL')
    parser.add_argument('--pa_model', choices=['abmil', 'gabmil'], default='abmil')
    parser.add_argument('--alignment_weight', type=float, default=0.)
    parser.add_argument('--patch_sampling', choices=['full', 'random', 'cluster'], default='full')
    parser.add_argument('--patch_count', type=int, default=128)
    parser.add_argument('--pathology_features', choices=['eagle_top25', 'trident_uni'], default='eagle_top25')
    args = parser.parse_args()
    import math
    if not math.isfinite(args.alignment_weight) or args.alignment_weight < 0:
        parser.error('--alignment_weight must be finite and nonnegative')
    if args.alignment_weight and args.task != 'pact_radiomics':
        parser.error('This alignment option applies to the Radiomics teacher only')
    if args.pathology_features != 'eagle_top25' and args.task != 'pathology':
        parser.error('--pathology_features applies to pathology only')
    if args.l2_normalize and args.task != 'pathology':
        parser.error('--l2_normalize is currently supported for pathology only')
    if args.pa_model != 'abmil' and args.task not in {'pathology', 'pact_radiomics', 'pact'}:
        parser.error('--pa_model applies to pathology or Radiomics teacher only')
    if args.patch_sampling != 'full' and (args.task != 'pathology' or args.pathology_features != 'trident_uni' or args.l2_normalize):
        parser.error('Patch sampling requires Raw trident_uni pathology')
    if args.patch_count < 1:
        parser.error('--patch_count must be positive')
    default_name = UNI_TAG if args.pathology_features == 'trident_uni' else TAGS[args.task]
    if args.patch_sampling != 'full':
        default_name = default_name.replace('_full_', f'_{args.patch_sampling}{args.patch_count}_')
    if args.l2_normalize:
        default_name = default_name.replace('_raw_', '_l2_')
    if args.task in {'pathology', 'pact'}:
        default_name = default_name.replace('_abmil_', f'_{args.pa_model}_')
    elif args.task == 'pact_radiomics' and args.pa_model != 'abmil':
        default_name = default_name.replace('eagle_top25_', f'eagle_top25_{args.pa_model}_', 1)
    if args.alignment_weight:
        default_name += f'_pamtalignk2_w{args.alignment_weight:g}'
    name = args.run_name or default_name
    if Path(name).name != name or name in {'.', '..'}:
        parser.error('--run_name must be a single directory name')
    data = ROOT / 'data/pact_v8/trident_uni' if args.pathology_features == 'trident_uni' else DATA
    if not (data / 'all_label_roi64.csv').is_file():
        raise FileNotFoundError(data / 'all_label_roi64.csv')
    results, checkpoints, command = arguments(args.task, name, args.pathology_features, args.l2_normalize, args.pa_model, args.alignment_weight)
    if args.dry_run:
        print('Task:', args.task)
        print('Results:', results)
        print('Checkpoints:', checkpoints)
        print('Arguments:', command)
        return
    for folder in (results, checkpoints):
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f'Existing run: {folder}. Use a distinct --run_name.')
    log = ROOT / 'logs/pact_v8' / args.task / (name + '.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    print('Training log:', log, flush=True)
    with log.open('x', buffering=1) as handle, redirect_stdout(handle), redirect_stderr(handle):
        execute(args.task, command, args.pathology_features, args.patch_sampling, args.patch_count)


def execute(task, command, pathology_features='eagle_top25', patch_sampling='full', patch_count=128):
    import torch
    torch.set_num_threads(4 if task in {'ct', 'pact'} else 1)
    sys.argv = [sys.argv[0], *command]
    if task == 'pathology':
        import path_train
        path_train.DEVICE = torch.device('cuda' if pathology_features == 'trident_uni' else 'cpu')
        if pathology_features == 'trident_uni' and not torch.cuda.is_available():
            raise RuntimeError('Full UNI v8 training requires CUDA')
        if patch_sampling == 'full':
            path_train.main()
        else:
            from pathology_sampling import run_sampling
            run_sampling(path_train, patch_sampling, patch_count)
    elif task == 'pact':
        import pact_spatial_train
        pact_spatial_train.main()
    elif task == 'ct':
        if not torch.cuda.is_available():
            raise RuntimeError('v8 MedicalNet training requires CUDA')
        import ct_train
        ct_train.main()
    else:
        import ct_radiomics_train
        ct_radiomics_train.main(teacher=task == 'pact_radiomics')


if __name__ == '__main__':
    main()
