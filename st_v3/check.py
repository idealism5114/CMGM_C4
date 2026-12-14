"""Read-only shape and gradient checks on the first validation windows."""
import torch
from st_v2.baselines import Control, DEEP
from st_v2.model import STV2
from .model import ABLATIONS, STV3


def check(data,device):
    torch.manual_seed(42)
    x,y,m = (a.to(device) for a in next(data.batches('val',60,2)))
    print(data.shape,flush=True)
    for name in ('full',*ABLATIONS,'ST_V2',*DEEP):
        if name in DEEP:
            model = Control(name,data.shape,60)
        elif name == 'ST_V2':
            model = STV2(data.shape)
        else:
            model = STV3(data.shape,name)
        model.to(device)
        pred = model(x)
        assert pred.shape==y.shape and torch.isfinite(pred).all(),name
        (pred[m]-y[m]).abs().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),name
        if name=='full':
            assert all(p.grad is not None for p in model.parameters())
        print(name,'PASS',flush=True)
