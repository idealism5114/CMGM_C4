import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import torch
from st_v2.test_pipeline import Fixture
from . import horizons as hz


class HorizonTests(unittest.TestCase):
    def test_sweep(self):
        torch.set_num_threads(2)
        data = Fixture()
        data.panel.targets = ['a','b','c']
        data.feature_names = ['simulated']
        args = SimpleNamespace(device='cpu',batch=4,window=60,seed_count=1,
            epochs=1,test=True,top_p=.7,ic_weight=.05,expert_weight=.2,route_weight=.1,tau=.25)
        def simulated(panel,split,h):
            ids,y,m = data.cache[split]
            mask = m[:,1:2].clone()
            if h==30 and split=='train':
                mask[:,:,1] = False
            return ids,y[:,1:2]*h/5,mask
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), patch.object(hz,'labels',simulated):
            out = Path(tmp)
            hz.sweep(data,args,out)
            df = hz.pd.read_csv(out/'TEST.csv')
            self.assertEqual(df.days.tolist(),list(hz.DAYS))
            self.assertTrue((df.n==8).all())
            self.assertAlmostEqual(df.Zero_MAE.iloc[-1],6*df.Zero_MAE.iloc[0])
            self.assertTrue(df.MAE.notna().all())
            hz.sweep(data,args,out)
