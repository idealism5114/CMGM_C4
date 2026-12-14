"""Full-node controls, adapted to multifeature inputs and four direct returns."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cmgm_c4.baselines.models import TRAINABLE, GraphTemporalBlock, AdaptiveGraphLearner
from .graphs import FullWaveNet, MSGNetCore, CrossGNNCore, dilations

SIMPLE = ('Zero','Median','Ridge')
DEEP = (*TRAINABLE,'DLinear','PatchTST','iTransformer')


def ridge(data, window=60, penalty=10.):
    """Per-product ridge on all assets' latest features and own historical returns.
    Dual systems share their Gram matrix, with a separate mask per commodity.
    """
    ids,y,m = data.split('train')
    x = data.x[ids].double().flatten(1)
    common = (x @ x.T).numpy()
    c = y.size(2)
    def history(origins):
        return data.x[origins[:,None] + torch.arange(1-window,1),-c:,0].double().numpy()
    own = history(ids)
    beta = np.zeros_like(y.numpy(),dtype=np.float64)
    intercept = np.zeros(y.shape[1:])
    for j in range(c):
        gram = common + own[:,:,j] @ own[:,:,j].T
        for h in range(4):
            keep = m[:,h,j].numpy()
            g = gram[keep][:,keep]
            g.flat[::len(g)+1] += penalty
            rhs = torch.tensor(np.stack((y[keep,h,j].numpy(),np.ones(len(g))),1))
            chol = torch.linalg.cholesky(torch.from_numpy(g))
            a,b = torch.cholesky_solve(rhs,chol).numpy().T
            intercept[h,j] = a.sum()/b.sum()
            beta[keep,h,j] = a-b*intercept[h,j]
    def predict(origins):
        cross = (data.x[origins].double().flatten(1) @ x.T).numpy()
        out = np.einsum('bt,thc->bhc',cross,beta) + intercept
        return out + np.einsum('bwc,twc,thc->bhc',history(origins),own,beta,optimize=True)
    return predict


class Control(nn.Module):
    def __init__(self, name, shape, window):
        super().__init__()
        n,f,c = shape['nodes'],shape['features'],shape['targets']
        self.name,self.c = name,c
        if name in ('RNN','LSTM','GRU'):
            self.core = getattr(nn,name)(n*f,128,2,batch_first=True,dropout=.1)
            self.head = nn.Linear(128,4*c)
        elif name == 'GraphWaveNet':
            self.core = FullWaveNet(n,f,window)
        elif name == 'MTGNN':
            self.embed = nn.Linear(f,64)
            self.graph = AdaptiveGraphLearner(n,embed_dim=10,alpha=.5,top_k=10)
            self.blocks = nn.ModuleList(GraphTemporalBlock(d) for d in dilations(window,3))
            self.head = nn.Linear(64,4)
        elif name in ('MSGNet','CrossGNN'):
            self.scalar = nn.Linear(f,1)
            self.core = (MSGNetCore if name=='MSGNet' else CrossGNNCore)(n,window)
        elif name == 'DLinear':
            self.trend = nn.Linear(window,4)
            self.residual = nn.Linear(window,4)
            self.head = nn.Linear(f,1)
        elif name in ('PatchTST','iTransformer','VanillaTransformer'):
            size = {'PatchTST':10*f,'iTransformer':window*f,'VanillaTransformer':n*f}[name]
            self.embed = nn.Linear(size,128)
            self.core = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                128,4,256,.1,batch_first=True),2,enable_nested_tensor=False)
            if name == 'PatchTST':
                patches = (window-10)//5 + 1
                self.pos = nn.Parameter(torch.randn(patches,128)*.02)
                self.head = nn.Linear(patches*128,4)
            elif name == 'iTransformer':
                self.head = nn.Linear(128,4)
            else:
                angle = torch.arange(window)[:,None]*torch.exp(-math.log(10000)*torch.arange(64)/64)
                self.register_buffer('pos',torch.stack((angle.sin(),angle.cos()),-1).flatten(1))
                self.head = nn.Linear(128,4*c)
        else:
            raise ValueError(name)

    def forward(self,x):
        b,t,n,f = x.shape
        name,c = self.name,self.c
        if name in ('RNN','GRU','LSTM'):
            return self.head(self.core(x.flatten(2))[0][:,-1]).view(b,4,c)
        if name == 'VanillaTransformer':
            mask = torch.ones(t,t,device=x.device,dtype=torch.bool).triu(1)
            z = self.core(self.embed(x.flatten(2))+self.pos,mask=mask)
            return self.head(z[:,-1]).view(b,4,c)
        if name == 'GraphWaveNet':
            return self.core(x.permute(0,3,2,1))[:,:,-c:,-1]
        if name == 'MTGNN':
            z,a = self.embed(x),self.graph()
            for block in self.blocks:
                z = block(z,a)
            return self.head(z[:,-1,-c:]).transpose(1,2)
        if name in ('MSGNet','CrossGNN'):
            return self.core(self.scalar(x).squeeze(-1))[:,:,-c:]
        if name == 'DLinear':
            z = x.permute(0,2,3,1).reshape(-1,f,t)
            avg = F.avg_pool1d(F.pad(z,(5,5),mode='replicate'),11,stride=1)
            out = self.head((self.trend(avg)+self.residual(z-avg)).transpose(1,2))
            return out.view(b,n,4)[:,-c:].transpose(1,2)
        if name == 'PatchTST':
            patches = x.transpose(1,2).unfold(2,10,5).reshape(b*n,-1,f*10)
            out = self.core(self.embed(patches)+self.pos)
            return self.head(out.flatten(1)).view(b,n,4)[:,-c:].transpose(1,2)
        z = self.core(self.embed(x.transpose(1,2).flatten(2)))
        return self.head(z[:,-c:]).transpose(1,2)
