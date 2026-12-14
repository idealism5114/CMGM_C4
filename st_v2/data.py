"""Read-only PortBench panel with synchronized forward curve observations."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cmgm_c4.common import read, sha
from cmgm_c4.data.panel import MarketPanel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'datasets/portbench_pysystemtrade/processed/v1'


def month(series):
    code = series.astype(str).str.replace(r'\.0$', '', regex=True)
    m = pd.to_numeric(code.str[4:6], errors='coerce')
    y = pd.to_numeric(code.str[:4], errors='coerce')
    return (12*y + m).where(code.str.fullmatch(r'\d{6}(?:\d{2})?') & m.between(1, 12))


def curve(frame):
    """Near minus later quote, and annualized log basis using delivery month gap."""
    p = frame.PRICE
    current = month(frame.PRICE_CONTRACT)
    far = frame.FORWARD
    gap = month(frame.FORWARD_CONTRACT) - current
    use_forward = (gap > 0) & (far > 0)
    other = far.where(use_forward, frame.CARRY)
    gap = gap.where(use_forward, month(frame.CARRY_CONTRACT) - current)
    good = gap.notna() & (gap != 0) & (p > 0) & (other > 0)
    near = p.where(gap > 0, other)
    later = other.where(gap > 0, p)
    ratio = later.where(good) / near.where(good)
    return np.stack([1-ratio, -np.log(ratio)*12/gap.abs().where(good)], -1)


def load_curves(panel):
    folder = panel.directory
    base = folder.parents[1]
    hashes = {r['path']: r['sha256'] for r in read(base/'PYSYSTEMTRADE_DOWNLOAD.json')['files']}
    dates = panel.arrays['reference_dates']
    values = []
    for name in panel.targets:
        rel = 'data/futures/multiple_prices_csv/' + name.removeprefix('FUT_') + '.csv'
        path = base/'raw/pysystemtrade'/rel
        if sha(path) != hashes[rel]:
            raise ValueError(f'Contract file changed: {path}')
        marks = pd.read_csv(folder/'futures_marks'/f'{name}.csv', index_col='reference_date').reindex(dates)
        frame = pd.read_csv(path).dropna(subset=['PRICE','PRICE_CONTRACT'])
        frame = frame.drop_duplicates('DATETIME', keep='last').set_index('DATETIME').reindex(marks.DATETIME)
        usable = marks.PRICE.notna().to_numpy()
        for field in ['PRICE', 'PRICE_CONTRACT']:
            if not np.allclose(frame[field].to_numpy()[usable], marks[field].to_numpy()[usable],
                               rtol=1e-9, atol=1e-9):
                raise ValueError(f'Unmatched {field} at {name}')
        if np.any(marks.DATETIME.str[:10].to_numpy()[usable] != dates[usable]):
            raise ValueError(f'Wrong archive day at {name}')
        v = curve(frame)
        v[~usable] = np.nan
        values.append(v)
    return np.stack(values, 1)


def standardize(values, train):
    x = np.where(np.isfinite(values), values, np.nan)
    fit = x[train]
    mean = np.nanmean(fit, axis=(0,1))
    sd = np.nanstd(fit, axis=(0,1))
    if not np.all(np.isfinite(sd) & (sd > 0)):
        raise ValueError('Insufficient TRAIN curve variation')
    z = np.clip((x-mean)/sd, -6, 6)
    return np.nan_to_num(z).astype('float32'), np.isfinite(x)


class Data:
    def __init__(self, directory=DEFAULT):
        p = self.panel = MarketPanel(directory)
        self.shape = dict(p.shape)
        a = p.arrays
        x = a['features']
        if x.shape[-1]!=26 or read(p.directory/'feature_registry.json')[0]['feature_name']!='return_1d':
            raise ValueError('Expected PortBench v1 feature order')
        valid = a['feature_valid_mask'] & a['feature_applicable_mask'] & a['input_valid_mask'][...,None]
        c = self.shape['targets']
        v, ok = standardize(load_curves(p), p.indices['train'])
        extra = np.zeros((*x.shape[:2], 2), dtype=np.float32)
        mask = np.zeros_like(extra, dtype=bool)
        extra[:, -c:] = v
        mask[:, -c:] = ok & a['input_valid_mask'][:, -c:, None]
        self.coverage = {k: dict(zip(p.targets, mask[ids,-c:,0].sum(0).tolist()))
                         for k, ids in p.indices.items() if k in ('train','val')}
        valid = np.concatenate((valid, mask), -1)
        values = np.concatenate((x, extra), -1)
        self.x = torch.from_numpy(np.concatenate((np.where(valid, values, 0.), valid), -1))
        self.shape['features'] = self.x.size(-1)
        self.cache = {}
        _, y, m = self.split('train')
        self.count = m.sum(0)
        self.scale = torch.from_numpy(np.nanstd(np.where(m, y, np.nan), axis=0)).clamp_min(1e-5)
        self.median = torch.from_numpy(np.nanmedian(np.where(m, y, np.nan), axis=0))
        self.split('val')

    def split(self, name, allow_test=False):
        if name == 'test' and not allow_test:
            raise ValueError('TEST requires explicit --test')
        if name not in self.cache:
            d = self.panel.dataset(name, allow_test=allow_test)
            self.cache[name] = (torch.tensor(d.origins), torch.tensor(d.a[name+'_targets']),
                                torch.tensor(d.a[name+'_label_valid_mask']))
        return self.cache[name]

    def batches(self, split, window, batch, shuffle=False, allow_test=False):
        origins, y, valid = self.split(split, allow_test)
        if origins.min() < window-1:
            raise ValueError('Insufficient warmup history')
        order = torch.randperm(len(y)) if shuffle else torch.arange(len(y))
        for idx in order.split(batch):
            rows = origins[idx,None] + torch.arange(1-window, 1)
            yield self.x[rows], y[idx], valid[idx]
