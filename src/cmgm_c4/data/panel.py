"""Load a parameterized, fully labeled market panel with causal forecasting windows."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cmgm_c4.baselines.adapter import MaskedNeutralAdapter
from cmgm_c4.common import read, sha
from cmgm_c4.evaluation.metrics import HORIZONS
from .dataset import FrozenDataset


class MarketPanel:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        manifest = self.directory / 'coverage.json'
        if not manifest.is_file():
            raise FileNotFoundError(f'No labeled dataset at {self.directory}. Build the full market panel first.')
        coverage = read(manifest)
        if coverage.get('full_target_coverage') is not True:
            raise ValueError('This is an input-only panel. Build the full labeled market dataset first.')
        assets = read(self.directory / 'asset_manifest.json')
        target = read(self.directory / 'target_manifest.json')
        self.targets = target['target_ids']
        self.horizons = tuple(target['horizons'])
        if self.horizons != HORIZONS or target['label_type'] != 'decimal_return':
            raise ValueError('Expected decimal returns at 1, 5, 10 and 20 sessions')
        ids = [asset['asset_id'] for asset in assets]
        markets = [asset['market'] for asset in assets]
        stocks, bonds = markets.count('stock'), markets.count('bond')
        n_targets = len(self.targets)
        if (min(stocks, bonds, n_targets) < 1 or len(set(ids)) != len(ids)
                or markets != ['stock'] * stocks + ['bond'] * bonds + ['commodity'] * n_targets
                or ids[stocks + bonds:] != self.targets):
            raise ValueError('Market blocks or ordered commodity target IDs do not match')

        names = ('features', 'input_valid_mask', 'feature_valid_mask', 'feature_applicable_mask',
                 'reference_dates', 'split', 'labels', 'label_valid_mask')
        self.arrays = {name: np.load(self.directory / f'{name}.npy', mmap_mode='r', allow_pickle=False)
                       for name in names}
        x = self.arrays['features']
        if x.ndim != 3 or x.shape[1] != len(assets) or x.dtype != np.float32:
            raise ValueError('Expected float32 features with shape [date, asset, feature]')
        self.shape = dict(nodes=len(assets), stocks=stocks, bonds=bonds, targets=n_targets,
                          features=x.shape[2])
        if self.shape != coverage['st_shape'] or list(x.shape) != coverage['feature_shape']:
            raise ValueError('Feature shape differs from the coverage manifest')
        n_dates = x.shape[0]
        label_shape = (n_dates, n_targets, len(self.horizons))
        shapes = dict(input_valid_mask=x.shape[:2], feature_valid_mask=x.shape,
                      feature_applicable_mask=x.shape[1:], reference_dates=(n_dates,),
                      split=(n_dates,), labels=label_shape, label_valid_mask=label_shape)
        for name, shape in shapes.items():
            array = self.arrays[name]
            if array.shape != shape or (name.endswith('_mask') and array.dtype != np.bool_):
                raise ValueError(f'Invalid shape or dtype for {name}')
        if self.arrays['labels'].dtype not in (np.float32, np.float64):
            raise ValueError('Expected floating-point decimal returns')
        dates = self.arrays['reference_dates']
        if dates.dtype.kind != 'U' or not np.all(dates[1:] > dates[:-1]):
            raise ValueError('Reference dates must be unique and ascending')
        split = self.arrays['split']
        self.indices = {name: np.flatnonzero(split == name.upper())
                        for name in ('warmup', 'train', 'val', 'test')}
        if not np.array_equal(np.concatenate(list(self.indices.values())), np.arange(n_dates)):
            raise ValueError('Expected chronological WARMUP, TRAIN, VAL and TEST blocks')

    def dataset(self, split, neutral=False, allow_test=False):
        if split not in ('train', 'val') and not (split == 'test' and allow_test):
            raise ValueError('Only TRAIN/VAL are available without explicit TEST authorization')
        return PanelDataset(self, split, neutral)

    def training_audit(self):
        """Fingerprint the TRAIN/VAL slice and its model-axis declarations."""
        digest = hashlib.sha256()
        for name in ('asset_manifest', 'target_manifest', 'feature_registry', 'coverage'):
            digest.update(sha(self.directory / f'{name}.json').encode())
        val_indices = self.indices['val']
        if not len(val_indices):
            raise ValueError('The panel has no VAL sessions')
        end = int(val_indices[-1]) + 1
        for name, array in self.arrays.items():
            value = array if name == 'feature_applicable_mask' else array[:end]
            digest.update(f'{name}:{value.shape}:{value.dtype.str}\n'.encode())
            if name == 'feature_applicable_mask':
                digest.update(np.ascontiguousarray(value).view(np.uint8))
            else:
                for start in range(0, end, 128):
                    digest.update(np.ascontiguousarray(value[start:start + 128]).view(np.uint8))
        return dict(dataset_sha256=digest.hexdigest(), shape=self.shape, target_ids=self.targets,
                    train_val_end=str(self.arrays['reference_dates'][end - 1]))


class PanelDataset(FrozenDataset):
    def __init__(self, panel, split, neutral):
        indices = panel.indices[split]
        labels = panel.arrays['labels'][indices]
        mask = panel.arrays['label_valid_mask'][indices]
        missing = np.argwhere(~mask.any(axis=0))
        if len(missing):
            pairs = ', '.join(f'{panel.targets[c]}/{panel.horizons[h]}d' for c, h in missing)
            raise ValueError(f'{split.upper()} lacks valid labels for {pairs}')
        if not np.isfinite(labels[mask]).all():
            raise ValueError(f'{split.upper()} has nonfinite valid labels')
        for h, horizon in enumerate(panel.horizons):
            ends = indices[mask[:, :, h].any(axis=1)] + horizon
            split_axis = panel.arrays['split']
            if (ends >= len(split_axis)).any() or (split_axis[ends] != split.upper()).any():
                raise ValueError(f'{split.upper()} labels cross the {horizon}-session boundary')
        keep = mask.any(axis=(1, 2))
        self.origins = indices[keep]
        self.windows = self.origins[:, None] + np.arange(-19, 1)
        self.dates = panel.arrays['reference_dates'][self.origins]
        self.split = split
        self.window_fields = dict(X='features', input_valid_mask='input_valid_mask',
                                  feature_valid_mask='feature_valid_mask')
        self.a = {name: panel.arrays[name] for name in self.window_fields.values()}
        self.a['feature_applicable_mask'] = panel.arrays['feature_applicable_mask']
        self.a[f'{split}_targets'] = np.where(mask[keep], labels[keep], 0.).transpose(0, 2, 1)
        self.a[f'{split}_label_valid_mask'] = mask[keep].transpose(0, 2, 1)
        self.adapter = None
        if neutral:
            stocks = panel.shape['stocks']
            end_bonds = stocks + panel.shape['bonds']
            self.adapter = MaskedNeutralAdapter(
                dict(stock=(0, stocks), bond=(stocks, end_bonds),
                     commodity=(end_bonds, panel.shape['nodes'])), panel.shape['features']
            )

    def __getitem__(self, index):
        row = super().__getitem__(index)
        if self.adapter is not None:
            names = ('X', 'input_valid_mask', 'feature_valid_mask', 'feature_applicable_mask')
            tensors = [torch.from_numpy(row.pop(name)).unsqueeze(0) for name in names]
            row['X'] = self.adapter(*tensors).squeeze(0)
        return row


def panel_loader(panel, split, neutral=False, allow_test=False, *, batch_size):
    return DataLoader(panel.dataset(split, neutral, allow_test), batch_size=batch_size,
                      shuffle=False, drop_last=False, num_workers=0)
