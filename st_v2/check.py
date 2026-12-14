import torch
from .model import STV2, ABLATIONS
from .baselines import DEEP, Control


def check(data):
    torch.set_num_threads(2)
    x,y,valid = next(data.batches('val',60,2))
    for name in ('full',*ABLATIONS,*DEEP):
        w = int(name[-2:]) if name.startswith('window') else 60
        model = Control(name,data.shape,w) if name in DEEP else STV2(data.shape,name)
        pred = model(x[:,-w:])
        assert pred.shape == y.shape and torch.isfinite(pred).all(), name
        (pred[valid]-y[valid]).abs().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        model.eval()
        with torch.no_grad():
            if name=='full':
                out,router,heads,adj = model(x,aux=True)
                assert torch.allclose(router.sum(-1),torch.ones_like(router[...,0]))
                assert torch.allclose(out,(router*heads).sum(-1).transpose(1,2))
                assert adj.shape == (2,data.shape['targets'],data.shape['nodes'])
                assert not torch.allclose(router[:,0],router[:,1])
                assert not torch.allclose(adj[0],adj[1])
            if name in ('futures_only','with_stock','with_bond'):
                changed = x.clone()
                s,b = data.shape['stocks'],data.shape['bonds']
                lo,hi = (s if name=='with_stock' else 0, s if name=='with_bond' else s+b)
                changed[:,:,lo:hi] = 1
                assert torch.allclose(model(changed),model(x))
            if name in ('uniform','global_route'):
                weights = model(x,aux=True)[1]
                assert torch.allclose(weights,weights[:,:1])
        print(name,'PASS',flush=True)


if __name__ == '__main__':
    from .data import Data
    data = Data()
    print(data.coverage['train'])
    check(data)
