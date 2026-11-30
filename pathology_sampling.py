"""Training-only patient/epoch seeded UNI patch sampling for the v8 main flow."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.utils.data import Dataset
from dataset import Path_Dataset, build_dataloader as original_loader


def allocate(capacities, total):
    capacities = np.asarray(capacities)
    quotas = np.zeros(len(capacities), dtype=np.int64)
    remaining = min(total, int(capacities.sum()))
    while remaining:
        active = np.flatnonzero(quotas < capacities)
        share, remainder = divmod(remaining, len(active))
        if share:
            added = np.minimum(share, capacities[active] - quotas[active])
            quotas[active] += added
            remaining -= int(added.sum())
        else:
            quotas[active[:remainder]] += 1
            remaining = 0
    return quotas


def select_patches(n, k, seed, epoch, patient, labels=None):
    if n < 1 or k < 1:
        raise ValueError('Positive patch count and sampling budget required')
    if n <= k:
        return np.arange(n)
    payload = json.dumps([int(seed), 'epoch_train', int(epoch), str(patient)], separators=(',', ':')).encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(payload).digest()[:16], 'little'))
    if labels is None:
        return np.sort(rng.choice(n, k, replace=False))
    labels = np.asarray(labels)
    if labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer) or (labels < 0).any():
        raise ValueError('Invalid cluster labels')
    groups, counts = np.unique(labels, return_counts=True)
    quotas = allocate(counts, k)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == group), int(quota), replace=False)
                                  for group, quota in zip(groups, quotas)]))


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            result.update(block)
    return result.hexdigest()


class PreparedDataset(Path_Dataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bags = [super(PreparedDataset, self).__getitem__(index)[0] for index in range(len(self))]
        self.labels = None

    def read_clusters(self, directory):
        self.labels = []
        for index, row in self.samples.iterrows():
            with np.load(Path(directory) / f'{row.pa_id}.npz', allow_pickle=False) as saved:
                labels = saved['labels']
                metadata = json.loads(str(saved['metadata']))
            raw = self.bags[index]
            if (metadata['source'] != str(Path(row.pa_path).resolve()) or metadata['source_sha256'] != sha256(row.pa_path)
                    or metadata['dimension'] != 1024 or metadata['n_patches'] != len(raw)
                    or metadata['n_clusters_requested'] != 8 or not metadata['cluster_input_l2']
                    or labels.shape != (len(raw),) or labels.dtype != np.int32
                    or (labels < 0).any() or (labels >= 8).any()
                    or hashlib.sha256(labels.tobytes()).hexdigest() != metadata['labels_sha256']):
                raise ValueError(f'Invalid cluster provenance for row {index}')
            self.labels.append(labels)
        print(f'Validated {len(self.labels)} per-WSI cluster caches', flush=True)

    def __getitem__(self, index):
        row = self.samples.iloc[index]
        return self.bags[index], torch.tensor(row.event, dtype=torch.long), torch.tensor(row.time, dtype=torch.float32), row.pa_id


class SampledDataset(Dataset):
    def __init__(self, source, indices, training, mode, k, seed):
        self.source, self.indices = source, list(indices)
        self.training, self.mode, self.k, self.seed, self.epoch = training, mode, k, seed, 0
        self.samples = source.samples.iloc[self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        raw, event, time, patient = self.source[index]
        if self.training:
            labels = self.source.labels[index] if self.mode == 'cluster' else None
            raw = raw[select_patches(len(raw), self.k, self.seed, self.epoch, patient, labels)]
        return raw, event, time, patient


class EpochLoader:
    def __init__(self, loader):
        self.loader, self.dataset = loader, loader.dataset

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        if self.dataset.training:
            self.dataset.epoch += 1
        return iter(self.loader)


def run_sampling(mainflow, mode, k):
    """Adapt data delivery while reusing the original model, loss and trainer."""
    if mode not in {'random', 'cluster'} or k < 1:
        raise ValueError('Unsupported sampling settings')
    original_evaluate, original_config = mainflow.evaluate_survival, mainflow.save_run_config
    result_root = None
    folds = 0

    def prepared(*args, **kwargs):
        data = PreparedDataset(*args, **kwargs)
        if mode == 'cluster':
            data.read_clusters(Path(args[0]) / 'cluster8')
        return data

    def loader(source, indices=None, batch_size=1, shuffle=False, num_workers=0, pin_memory=True):
        if num_workers != 0:
            raise ValueError('Epoch sampling currently requires num_workers=0')
        subset = SampledDataset(source, range(len(source)) if indices is None else indices, shuffle, mode, k, 123)
        return EpochLoader(original_loader(subset, batch_size=batch_size, shuffle=shuffle,
                                           num_workers=0, pin_memory=pin_memory))

    def evaluate(model, train_loader, val_loader, *args, **kwargs):
        nonlocal folds
        train_loader.dataset.training = False
        value = original_evaluate(model, train_loader, val_loader, *args, **kwargs)
        folds += 1
        return value

    def config(args, *other, **kwargs):
        nonlocal result_root
        if args.seed != 123 or args.l2_normalize or args.feature_dim != 1024:
            raise ValueError('Sampling control requires seed123 Raw UNI1024')
        kwargs['extra'] = dict(kwargs.get('extra', {}), version='pact_v8',
            train_patch_sampling=mode, patches_per_patient=k, epoch_resampling=True,
            validation_patches='full WSI', train_evaluation_patches='full WSI',
            cluster_input_l2=(mode == 'cluster'), model_input_l2=False)
        original_config(args, *other, **kwargs)
        result_root = Path(args.results_root)
        files = [Path(__file__), Path(mainflow.__file__), Path(args.data_dir)/'all_label_roi64.csv']
        (result_root/'sampling_source_sha256.json').write_text(json.dumps({str(p):sha256(p) for p in files}, indent=2))

    with patch.object(mainflow, 'Path_Dataset', prepared), patch.object(mainflow, 'build_dataloader', loader), \
         patch.object(mainflow, 'evaluate_survival', evaluate), patch.object(mainflow, 'save_run_config', config):
        mainflow.main()
    if folds != 5:
        raise RuntimeError('Incomplete five-fold sampling run')
    (result_root/'sampling_completed.json').write_text(json.dumps(dict(status='completed', folds=folds,
        sampling=mode, k=k, validation='full WSI')))
