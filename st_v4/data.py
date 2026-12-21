"""Fixed US-Market V1 input schema. No test-dependent feature selection."""
import torch

from cmgm_c4.common import read
from st_v2.data import Data as OriginalData, ROOT

DEFAULT = ROOT / 'datasets/us_market_v1/processed/v1'
# Zero-based panel indices. The two curve features are appended after the panel.
UNUSED = {12: 'amount_change_1d', 13: 'turnover_pct', 14: 'open_interest_change_1d',
          15: 'ohlc_range', 25: 'credit_spread_bps'}
KEEP = tuple(i for i in range(28) if i not in UNUSED)


def compact(x):
    if x.size(-1) != 56:
        raise ValueError('Expected 28 features and 28 masks')
    if any(x[...,28+i].bool().any() for i in UNUSED):
        raise ValueError('The US-Market V1 excluded features contain valid data')
    return x.index_select(-1,torch.tensor(KEEP + tuple(28+i for i in KEEP)))


class Data(OriginalData):
    def __init__(self, directory=DEFAULT, *, compact_input=False):
        super().__init__(directory)
        registry = read(self.panel.directory/'feature_registry.json')
        names = [r['feature_name'] for r in registry] + ['curve_spread','annualized_basis']
        if compact_input and (self.shape['stocks'],self.shape['bonds'],self.shape['targets']) == (701,38,32):
            if any(names[i]!=name for i,name in UNUSED.items()) or names[9]!='volatility_20d':
                raise ValueError('Unexpected US-Market V1 feature order')
            self.x = compact(self.x)
            self.shape['features'] = self.x.size(-1)
            names = [names[i] for i in KEEP]
        self.feature_names = names
