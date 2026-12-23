"""China V1 panel, with on-disk curve channels and the unchanged V4 batch interface."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
DEFAULT = BASE/'processed/v1'
sys.path[:0] = [str(ROOT/'src'), str(ROOT), str(ROOT/'tools')]

import numpy as np
import torch
from cmgm_c4.common import read
from cmgm_c4.data.panel import MarketPanel
from st_v2.data import Data as WindowData
from _triweave_features import registry

NAMES = [r['feature_name'] for r in registry()] + ['curve_spread','annualized_basis']


class ChinaData(WindowData):
    def __init__(self, directory=DEFAULT):
        p = self.panel = MarketPanel(directory)
        self.feature_names = [r['feature_name'] for r in read(p.directory/'feature_registry.json')]
        if (read(p.directory/'coverage.json').get('protocol')!='CHINA_MARKET_V1'
                or self.feature_names != NAMES or p.shape['features']!=28):
            raise ValueError('Expected China V1 feature order')
        self.shape = dict(p.shape, features=56)
        a = p.arrays
        c = self.shape['targets']
        self.coverage = {k: dict(zip(p.targets, a['feature_valid_mask'][ids,-c:,26].sum(0).tolist()))
                         for k,ids in p.indices.items() if k in ('train','val')}
        self.x = torch.empty((*a['features'].shape[:2],56),dtype=torch.float32)
        for start in range(0,len(self.x),64):
            sl = slice(start,start+64)
            mask = (a['feature_valid_mask'][sl] & a['feature_applicable_mask']
                    & a['input_valid_mask'][sl,...,None])
            self.x[sl,:,:28].numpy()[:] = np.where(mask,a['features'][sl],0)
            self.x[sl,:,28:].numpy()[:] = mask
        self.cache = {}
        _, y, m = self.split('train')
        self.count = m.sum(0)
        values = np.where(m.numpy(),y.numpy(),np.nan)
        self.scale = torch.from_numpy(np.nanstd(values,axis=0)).clamp_min(1e-5)
        self.median = torch.from_numpy(np.nanmedian(values,axis=0))
        self.split('val')

    def split(self, name, allow_test=False):
        first = name not in self.cache
        origins,y,mask = super().split(name,allow_test)
        if first:
            keep = mask[:,1].any(1)
            self.cache[name] = origins[keep],y[keep],mask[keep]
        return self.cache[name]
