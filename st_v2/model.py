"""Product-resolved spatiotemporal mixture. Outputs are in units of TRAIN volatility."""
import torch
from torch import nn

ABLATIONS = ('futures_only', 'with_stock', 'with_bond', 'pooled', 'global_route',
             'uniform', 'no_moe', 'no_spatial', 'no_temporal', 'no_short', 'no_long',
             'static_graph', 'dynamic_graph', 'no_curve', 'only5', 'equal_loss',
             'scaled_loss', 'window20', 'window40')


def masked_weights(scores, mask, dim):
    w = scores.masked_fill(~mask, -1e9).softmax(dim) * mask
    return w / w.sum(dim, keepdim=True).clamp_min(1e-8)


class STV2(nn.Module):
    def __init__(self, shape, variant='full', width=64):
        super().__init__()
        if variant not in ('full', *ABLATIONS):
            raise ValueError(variant)
        self.variant = variant
        self.c = shape['targets']
        n = shape['nodes']
        self.sizes = (shape['stocks'], shape['bonds'], self.c)
        self.proj = nn.ModuleList(nn.Sequential(nn.Linear(shape['features'], width),
                                               nn.LayerNorm(width), nn.GELU()) for _ in self.sizes)
        self.time_score = nn.Linear(width, 1)
        self.ids = nn.Parameter(torch.randn(n,width)*.05)
        self.src = nn.Parameter(torch.randn(n,16)*.1)
        self.dst = nn.Parameter(torch.randn(self.c,16)*.1)
        self.query = nn.Linear(width,width)
        self.key = nn.Linear(width,width)
        self.value = nn.Linear(width,width)
        self.mix = nn.Parameter(torch.zeros(()))
        self.graph_out = nn.Sequential(nn.Linear(width*2,width), nn.LayerNorm(width), nn.GELU())
        self.short = nn.GRU(width,width,batch_first=True)
        self.long = nn.GRU(width,width,batch_first=True)
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(width,32), nn.GELU(), nn.Linear(32,4))
                                   for _ in range(3))
        self.period = nn.Parameter(torch.randn(4,16)*.1)
        self.router = nn.Sequential(nn.Linear(width*4+16,64),nn.GELU(),nn.Linear(64,3))
        self.direct = nn.Linear(width,4)
        self.register_buffer('enabled', torch.tensor([
            variant not in ('no_spatial',), variant not in ('no_temporal','no_short'),
            variant not in ('no_temporal','no_long')]))
        # Keep initialization of all common parameters identical for paired variants.
        if variant != 'no_moe':
            del self.direct

    def spatial(self, z, valid):
        w = masked_weights(self.time_score(z).squeeze(-1), valid, 1)
        nodes = (z*w[...,None]).sum(1) + self.ids
        target = nodes[:, -self.c:]
        available = valid.any(1)[:,None,:]
        static = masked_weights((self.dst @ self.src.T)[None], available, -1)
        score = self.query(target) @ self.key(nodes).transpose(1,2) / nodes.size(-1)**.5
        dynamic = masked_weights(score, available, -1)
        adj = torch.lerp(static, dynamic, self.mix.sigmoid())
        if self.variant == 'static_graph':
            adj = static
        if self.variant == 'dynamic_graph':
            adj = dynamic
        return self.graph_out(torch.cat((target, adj @ self.value(nodes)), -1)), adj

    def forward(self, x, aux=False):
        v = self.variant
        if v == 'no_curve':
            x = x.clone()
            x[..., [26,27,54,55]] = 0
        valid = x[...,x.size(-1)//2:].bool().any(-1)
        z = torch.cat([f(block) for f, block in zip(self.proj, x.split(self.sizes,2))],2)
        s,b,c = self.sizes
        if v in ('futures_only','with_bond'):
            valid[:,:,:s] = False
        if v in ('futures_only','with_stock'):
            valid[:,:,s:s+b] = False
        z = z * valid[...,None]
        batch, steps, _, d = z.shape
        seq = z[:,:,-c:].transpose(1,2).reshape(batch*c,steps,d)
        empty = z.new_zeros(batch,c,d)
        graph, adj = (empty,None) if v == 'no_spatial' else self.spatial(z,valid)
        short = empty if v in ('no_short','no_temporal') else self.short(seq[:,-10:])[1].reshape(batch,c,d)
        long = empty if v in ('no_long','no_temporal') else self.long(seq)[1].reshape(batch,c,d)
        bank = torch.stack([graph,short,long],2)
        if v == 'pooled':
            bank = bank.mean(1,keepdim=True).expand(-1,c,-1,-1)
        identity = self.ids[-c:].expand(batch,-1,-1)
        if v == 'no_moe':
            return self.direct(bank.mean(2)+identity).transpose(1,2)
        candidates = torch.stack([head(h+identity) for head,h in zip(self.heads,bank.unbind(2))],-1)
        context = torch.cat((bank.flatten(2),identity),-1)
        if v == 'global_route':
            context = context.mean(1,keepdim=True).expand(-1,c,-1)
        inputs = torch.cat((context[:,:,None].expand(-1,-1,4,-1),
                            self.period.expand(batch,c,-1,-1)), -1)
        logits = self.router(inputs)
        weights = masked_weights(torch.zeros_like(logits) if v=='uniform' else logits, self.enabled, -1)
        pred = (candidates*weights).sum(-1).transpose(1,2)
        return (pred,weights,candidates,adj) if aux else pred
