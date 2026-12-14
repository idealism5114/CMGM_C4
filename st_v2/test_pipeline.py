"""Fast CPU checks on invented tensors only. Never read the financial panel."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from .data import Data, curve, standardize
from .experiment import run, objective


class Fixture(Data):
    def __init__(self):
        torch.manual_seed(23)
        self.shape = dict(nodes=8,stocks=3,bonds=2,targets=3,features=56)
        self.x = torch.randn(73,8,56)
        self.x[:,:,28:] = 1.
        self.cache = {}
        self.coverage = {}
        for split, start in [('train',59),('val',65),('test',69)]:
            n = 6 if split=='train' else 4
            y = torch.randn(n,4,3,dtype=torch.double)*.02
            mask = torch.ones_like(y,dtype=torch.bool)
            mask[0,0,0] = False
            self.cache[split] = (torch.arange(start,start+n),y,mask)
        _,y,m = self.cache['train']
        self.median = torch.nanmedian(y.masked_fill(~m,torch.nan),0).values
        self.scale = torch.ones(4,3)*.02
        self.count = m.sum(0)
        self.panel = SimpleNamespace(training_audit=lambda:dict(fake=True),
            indices={k:v[0].numpy() for k,v in self.cache.items()},
            arrays=dict(reference_dates=np.arange(73),labels=np.arange(73),label_valid_mask=np.ones(73)))


class Pipeline(unittest.TestCase):
    def test_temporal_coverage(self):
        from .baselines import Control
        torch.manual_seed(12)
        torch.set_num_threads(2)
        data = Fixture()
        for window in (20,40,60):
            for name in ('GraphWaveNet','MTGNN','MSGNet','CrossGNN'):
                model = Control(name,data.shape,window).eval()
                x = data.x[:window].unsqueeze(0).clone().requires_grad_()
                out = model(x)
                grad, = torch.autograd.grad(out.square().sum(),x)
                magnitude = grad.abs().sum((0,2,3))
                self.assertTrue(torch.isfinite(magnitude).all())
                self.assertTrue((magnitude>0).all(), (window,name,magnitude))
                if name in ('MSGNet','CrossGNN'):
                    self.assertEqual(model.core.horizon_head.in_features,window)

    def test_curves(self):
        frame = pd.DataFrame(dict(PRICE=[100]*3,PRICE_CONTRACT=[20240300]*3,
            FORWARD=[110,np.nan,100],FORWARD_CONTRACT=[20240500,20240400,20240300],
            CARRY=[99,80,np.nan],CARRY_CONTRACT=[20240200]*3))
        values = curve(frame)
        np.testing.assert_allclose(values[:2,0],[-.1,-.25])
        self.assertTrue(np.isnan(values[2]).all())
        raw = np.arange(12,dtype=float).reshape(3,2,2)
        z,_ = standardize(raw,[0,1])
        raw[-1] = 100
        np.testing.assert_array_equal(z[:2],standardize(raw,[0,1])[0][:2])

    def test_objective(self):
        data = Fixture()
        _,y,m = data.split('train')
        err = objective(torch.zeros_like(y),y,m,data.scale,data.count,len(y),'only5')
        truth = np.nanmean(np.where(m,y.abs(),np.nan),axis=0)[1].mean()
        self.assertAlmostEqual(err.item(),truth)

    def test_suite(self):
        torch.set_num_threads(2)
        data = Fixture()
        args = SimpleNamespace(device='cpu',batch=4,window=60,seed_count=1,
                               suite=True,epochs=1,test=True)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            run(data,args,root)
            report = (root/'TEST.md').read_text()
            self.assertIn('Ridge',report)
            self.assertIn('PatchTST',report)
            run(data,args,root)
            self.assertEqual(report,(root/'TEST.md').read_text())
            data.x[70,0,0] += 1
            with self.assertRaises(ValueError):
                run(data,args,root)

    def test_resume(self):
        from unittest.mock import patch
        from .experiment import checkpoint
        data = Fixture()
        torch.set_num_threads(2)
        args = SimpleNamespace(device='cpu',batch=4,window=60,seed_count=2,
                               suite=False,epochs=2,test=False)
        def interrupt(path,state):
            checkpoint(path,state)
            raise InterruptedError()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with patch('st_v2.experiment.checkpoint',interrupt),self.assertRaises(InterruptedError):
                run(data,args,root/'restart')
            run(data,args,root/'restart')
            run(data,args,root/'normal')
            report = (root/'normal/VAL.md').read_text()
            self.assertIn('±',report)
            self.assertEqual(report,(root/'restart/VAL.md').read_text())
            self.assertFalse((root/'normal/TEST.md').exists())
