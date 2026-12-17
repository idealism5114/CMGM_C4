import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import torch
from st_v2.test_pipeline import Fixture
from . import experiment as ex
from .data import compact, UNUSED
from .model import nucleus, STV4, objective


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.data = Fixture()
        self.data.x[..., [28+i for i in UNUSED]] = 0
        self.data.x = compact(self.data.x)
        self.data.shape['features'] = 46
        self.data.panel.targets = ['a','b','c']
        self.args = SimpleNamespace(device='cpu',batch=4,window=60,seed_count=1,
            suite=True,epochs=1,test=True,top_p=.7,ic_weight=.05,expert_weight=.2,
            route_weight=.1,tau=.25)

    def test_layout(self):
        x = torch.arange(56,dtype=torch.float32)
        x[[28+i for i in UNUSED]] = 0
        kept = list(range(12))+list(range(16,25))+[26,27]
        self.assertEqual(compact(x).tolist(),kept+[i+28 for i in kept])
        x[40] = 1
        with self.assertRaises(ValueError):
            compact(x)
        x = self.data.x[:60].unsqueeze(0)
        model = STV4(self.data.shape,'no_curve').eval()
        masked = x.clone()
        masked[...,[21,22,44,45]] = 0
        with torch.no_grad():
            torch.testing.assert_close(model.encode(x), super(STV4,model).encode(masked))

    def test_gate(self):
        x = torch.tensor([[.125,.25,.5,.125],[.25]*4,[0.,0.,1.,0.]])
        torch.testing.assert_close(nucleus(x,.75),torch.tensor([[0,1/3,2/3,0],[1/3,1/3,1/3,0],[0,0,1,0]]))
        torch.testing.assert_close(nucleus(x,1),x)
        torch.testing.assert_close(nucleus(x,.8)[1],x[1])
        with self.assertRaises(ValueError):
            nucleus(x,0)

    def test_gradient(self):
        d = self.data
        x,y,m = next(d.batches('train',60,2))
        model = STV4(d.shape,top_p=.1)
        pred,info = model(x,True)
        self.assertEqual(pred.shape,(2,3))
        self.assertTrue((info['weights'].amax(-1)==1).all())
        torch.testing.assert_close(pred,(info['weights']*info['experts']).sum(-1))
        loss = objective(pred,info,y[:,1].float(),m[:,1],d.scale[1],d.count[1],6,'full',0.,self.args)
        loss.backward()
        self.assertGreater(model.route[-1].weight.grad.norm().item(),0.)
        for head in model.heads:
            self.assertGreater(head[-1].weight.grad.norm().item(),0.)

    def test_suite(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            ex.run(self.data,self.args,out)
            self.assertEqual(len(ex.read(out/'test_complete.json')['models']),len(ex.NAMES))
            self.assertIsNone(ex.read(out/'seed42/Zero/test.json')['IC'])
            self.assertAlmostEqual(sum(ex.read(out/'seed42/full/test.json')['routing']['k_pct']),100)
            self.assertEqual(ex.read(out/'seed42/no_temporal/test.json')['routing']['mean_k'],1.)
            before = (out/'TEST.md').read_text()
            ex.run(self.data,self.args,out)
            self.assertEqual(before,(out/'TEST.md').read_text())
            self.args.top_p=.8
            with self.assertRaises(ValueError):
                ex.run(self.data,self.args,out)

    def test_resume(self):
        self.args.suite = False
        self.args.epochs = 2
        save = ex.checkpoint
        def halt(path,state):
            save(path,state)
            raise InterruptedError()
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            with patch.object(ex,'checkpoint',halt),self.assertRaises(InterruptedError):
                ex.run(self.data,self.args,out/'restart')
            for path in ['restart','straight']:
                ex.run(self.data,self.args,out/path)
            self.assertEqual((out/'restart/TEST.md').read_text(),(out/'straight/TEST.md').read_text())
