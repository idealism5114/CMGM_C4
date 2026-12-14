"""Synthetic regression checks. Run with PYTHONPATH=src python -m unittest st_v3.test_v3."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from st_v2.test_pipeline import Fixture
from .model import STV3
from .experiment import run, checkpoint, NAMES, percentage, fmt, read


class V3Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.data = Fixture()
        self.x = self.data.x[:60].unsqueeze(0).expand(2,-1,-1,-1).clone()
        self.x[1,:15] = 0
        self.args = SimpleNamespace(device='cpu',batch=4,window=60,seed_count=1,
                                    suite=True,epochs=1,test=True)

    def model(self,name='full'):
        torch.manual_seed(42)
        return STV3(self.data.shape,name).eval()

    @torch.no_grad()
    def test_causality_and_masks(self):
        model = self.model()
        self.x[:,:,-1] = 0
        y,a = model(self.x,True)
        self.assertEqual(tuple(y.shape),(2,4,3))
        for k in ('regimes','weights'):
            torch.testing.assert_close(a[k].sum(-1),torch.ones_like(a[k][...,0]))
        torch.testing.assert_close(y,(a['weights']*a['experts']).sum(-1).transpose(1,2))
        self.assertFalse(a['graph'][:,:,-1].any())
        self.assertFalse(a['micro'][:,-1].any())
        self.assertTrue(torch.isfinite(y).all())
        changed = self.x.clone()
        changed[:,30:,:,:28] += 5
        b = model(changed,True)[1]
        torch.testing.assert_close(a['regimes'][:,:30],b['regimes'][:,:30])
        self.assertFalse(torch.allclose(a['regimes'][:,30:],b['regimes'][:,30:]))
        self.assertFalse(torch.allclose(a['graph'],b['graph']))
        self.assertFalse(torch.allclose(a['micro'][:,0],a['micro'][:,1]))
        self.assertFalse(torch.allclose(a['weights'][:,0],a['weights'][:,1]))
        self.assertFalse(torch.allclose(a['weights'][:,:,0],a['weights'][:,:,1]))

    @torch.no_grad()
    def test_ablations(self):
        for name,lo,hi in [('with_bond',0,3),('with_stock',3,5),('futures_only',0,5)]:
            model = self.model(name)
            changed = self.x.clone()
            changed[:,:,lo:hi] = 2
            torch.testing.assert_close(model(changed),model(self.x))
        for name,axis in [('global_route',1),('shared_horizon',2)]:
            w = self.model(name)(self.x,True)[1]['weights']
            torch.testing.assert_close(w,w.mean(axis,keepdim=True).expand_as(w))
        for name,inactive in [('no_temporal',[0,1,3]),('no_micro',[1]),
                              ('no_spatial',[2,3]),('no_interaction',[3])]:
            a = self.model(name)(self.x,True)[1]
            self.assertFalse(a['weights'][...,inactive].any())
        a = self.model('uniform_state')(self.x,True)[1]
        torch.testing.assert_close(a['regimes'],torch.full_like(a['regimes'],1/3))
        z = self.model('shared_micro')(self.x,True)[1]['micro']
        torch.testing.assert_close(z[:,0],z[:,1])
        a = self.model('no_state_graph')(self.x,True)[1]
        torch.testing.assert_close(a['graph'][0],a['graph'][1])

    def test_suite(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as log:
            out = Path(tmp)
            run(self.data,self.args,out)
            text = (out/'TEST.md').read_text()
            self.assertIn(text,log.getvalue())
            self.assertEqual(len(text.splitlines()),len(NAMES)+3)
            full = read(out/'seed42/full/test.json')
            zero = read(out/'seed42/Zero/test.json')
            self.assertIn(fmt([percentage(zero['primary'],full['primary'])],True),text)
            self.assertIn('diagnostics',full)
            run(self.data,self.args,out)
            self.assertEqual(text,(out/'TEST.md').read_text())
            self.data.x[70,0,0] += 3
            with self.assertRaises(ValueError):
                run(self.data,self.args,out)

    def test_resume(self):
        def stop(path,value):
            checkpoint(path,value)
            raise InterruptedError()
        self.args.suite,self.args.test = False,False
        self.args.seed_count,self.args.epochs = 2,2
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            with patch('st_v3.experiment.checkpoint',stop),self.assertRaises(InterruptedError):
                run(self.data,self.args,out/'restart')
            run(self.data,self.args,out/'restart')
            run(self.data,self.args,out/'straight')
            text = (out/'restart/VAL.md').read_text()
            self.assertEqual(text,(out/'straight/VAL.md').read_text())
            self.assertIn('±',text)
            self.assertFalse((out/'restart/TEST.md').exists())
