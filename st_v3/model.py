"""Shared macro regimes, product-specific neural dynamics and regime-guided graph propagation."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from cmgm_c4.models._native.spatial import EdgeAttnMixHop
from cmgm_c4.models._native.temporal import LongMemoryTransformer, MarkovRegimeFilter
from cmgm_c4.models.backbone import masked_softmax, zero


EXPERTS = ('macro', 'micro', 'spatial', 'interaction')
ABLATIONS = {
    'futures_only': '仅期货',
    'with_stock': '去债券',
    'with_bond': '去股票',
    'no_temporal': '去时间分支',
    'no_spatial': '去空间分支',
    'no_moe': '去 MoE（特征均值共享头）',
    'no_transformer': '去因果 Transformer',
    'no_markov': '去 Markov 先验',
    'uniform_state': '状态等概率',
    'shared_transition': '共享状态转移网络',
    'shared_micro': '全商品共享微状态',
    'no_micro': '去微状态及其融合输入',
    'no_state_graph': '去状态对图的调制',
    'single_hop': '仅一跳边注意力',
    'plain_mixhop': '普通 MixHop',
    'no_interaction': '去时空交互专家',
    'global_route': '商品共享路由',
    'shared_horizon': '周期共享路由',
    'uniform': '四专家等权',
    'no_curve': '去期限结构',
    'only5': '仅训练五日目标',
}


class StateDynamics(nn.Module):
    """K independent MLPs, packed on a state axis to avoid one kernel per product."""
    def __init__(self, k, width):
        super().__init__()
        self.k, self.width = k, width
        self.filter = MarkovRegimeFilter(d_model=128, K=k)
        self.inputs = nn.Linear(128 + 2*width, k*width)
        self.recurrent = nn.Parameter(torch.empty(k, width, width))
        self.readout = nn.Parameter(torch.empty(k, width, width))
        self.bias = nn.Parameter(torch.zeros(k, 1, width))
        for bank in (self.recurrent, self.readout):
            for matrix in bank:
                nn.init.xavier_uniform_(matrix)

    def forward(self, h, days, products, valid, identity, variant):
        b, t, c, d = products.shape
        p = h.new_full((b, self.k), 1/self.k)
        transition = self.filter.transition_matrix()
        shared = variant == 'shared_micro'
        if shared:
            products = torch.zeros_like(products[:,:,:1])
            identity = torch.zeros_like(identity[:1])
            valid = days[...,None]
        n = products.size(2)
        z = products.new_zeros(b,n,d)
        if variant != 'no_micro':
            inp = torch.cat((h[:,:,None].expand(-1,-1,n,-1), products,
                             identity.expand(b,t,n,d)), -1)
            base = self.inputs(inp).view(b,t,n,self.k,d).permute(1,3,0,2,4)
        probabilities, losses = [], []
        for i in range(t):
            if variant == 'uniform_state':
                kl = h.new_zeros(b)
            elif variant == 'no_markov':
                evidence = self.filter.regime_evidence(h[:,i])
                p = torch.where(days[:,i,None], evidence.softmax(-1), p)
                kl = h.new_zeros(b)
            else:
                _, _, updated, kl = self.filter.step(h[:,i], p, transition)
                p = torch.where(days[:,i,None], updated, p)
            probabilities.append(p)
            losses.append(kl*days[:,i])
            if variant == 'no_micro':
                continue
            # The same transition function for every regime is equivalent to using
            # one candidate, because the probabilities sum to one.
            k = 1 if variant == 'shared_transition' else self.k
            rec = z.reshape(b*n,d) @ self.recurrent[:k]
            hidden = F.gelu(base[i,:k].reshape(k,b*n,d) + rec)
            proposals = (hidden @ self.readout[:k] + self.bias[:k]).tanh().view(k,b,n,d)
            update = proposals[0] if k == 1 else torch.einsum('bk,kbnd->bnd',p,proposals)
            z = torch.where(valid[:,i,:,None], update, z)
        kl = torch.stack(losses,1).sum()/days.sum().clamp_min(1)
        return z.expand(-1,c,-1), torch.stack(probabilities,1), kl


class StateGraph(nn.Module):
    """Mix regime-specific directed graph priors, then propagate on all nodes."""
    def __init__(self, nodes, k, width):
        super().__init__()
        self.time_score = nn.Linear(width,1)
        self.src = nn.Parameter(torch.randn(k,nodes,16)*.3)
        self.dst = nn.Parameter(torch.randn(k,nodes,16)*.3)
        self.blocks = nn.ModuleList([
            EdgeAttnMixHop(width,width,K=2,n_heads=8,self_heads=0,prior_scale=.5)
            for _ in range(2)])
        self.norm = nn.LayerNorm(width)

    @staticmethod
    def propagate(block, x, adj, valid, plain, hops):
        b,n,d = x.shape
        state = x
        out = block.Ws[0](x)
        prior = block.prior_scale * adj.clamp_min(1e-8).log()[:,None]
        for step in range(1,hops+1):
            if plain:
                msg = adj @ state
            else:
                q,k,v = [proj(state).reshape(b,n,block.n_heads,block.head_dim).transpose(1,2)
                         for proj in (block.q,block.k,block.v)]
                scores = (q @ k.transpose(-1,-2))/math.sqrt(block.head_dim) + prior
                attn = masked_softmax(scores,valid[:,None,None,:],-1)
                msg = (block.attn_drop(attn) @ v).transpose(1,2).reshape(b,n,d)
                msg = block.out_proj(msg)
            state = zero(block.beta*x+(1-block.beta)*msg,valid)
            out = out + block.Ws[step](state)
        return zero(out,valid)

    def forward(self, x, valid, p, ids, variant):
        alpha = masked_softmax(self.time_score(x).squeeze(-1),valid,1)
        present = valid.any(1)
        nodes = zero((x*alpha[...,None]).sum(1)+ids,present)
        if variant == 'no_state_graph':
            p = torch.full_like(p,1/p.size(-1))
        logits = self.dst @ self.src.transpose(-1,-2)
        graphs = masked_softmax(logits.expand(len(x),-1,-1,-1),present[:,None,None,:],-1)
        adj = torch.einsum('bk,bkij->bij',p,graphs)*present[:,:,None]
        one = variant == 'single_hop'
        nodes = self.propagate(self.blocks[0],nodes,adj,present,variant=='plain_mixhop',1 if one else 2)
        if not one:
            nodes = self.propagate(self.blocks[1],F.relu(nodes),adj,present,variant=='plain_mixhop',2)
        return zero(self.norm(nodes),present), adj


class STV3(nn.Module):
    def __init__(self, shape, variant='full'):
        super().__init__()
        if variant != 'full' and variant not in ABLATIONS:
            raise ValueError(variant)
        self.variant = variant
        self.sizes = shape['stocks'],shape['bonds'],shape['targets']
        self.c = shape['targets']
        d, k = 64, 3
        self.encoders = nn.ModuleList(nn.Sequential(nn.Linear(shape['features'],d),
                                      nn.LayerNorm(d),nn.GELU()) for _ in self.sizes)
        self.ids = nn.Parameter(torch.randn(shape['nodes'],d)*.05)
        self.score = nn.ModuleList(nn.Linear(d,1) for _ in self.sizes)
        self.daily = nn.Sequential(nn.Linear(6*d,128),nn.LayerNorm(128))
        self.transformer = LongMemoryTransformer(max_len=60)
        self.dynamics = StateDynamics(k,d)
        self.graph = StateGraph(shape['nodes'],k,d)
        self.macro = nn.Sequential(nn.Linear(128,d),nn.LayerNorm(d))
        self.micro = nn.Sequential(nn.Linear(d,d),nn.LayerNorm(d))
        self.fuse = nn.Sequential(nn.Linear(2*d,d),nn.GELU())
        self.interaction = nn.Sequential(nn.Linear(3*d,d),nn.GELU())
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(d,32),nn.GELU(),nn.Linear(32,4))
                                   for _ in EXPERTS)
        self.horizons = nn.Parameter(torch.randn(4,16)*.1)
        self.route = nn.Sequential(nn.Linear(5*d+16,64),nn.GELU(),nn.Linear(64,4))
        self.register_buffer('active',torch.tensor([
            variant != 'no_temporal', variant not in ('no_temporal','no_micro'),
            variant != 'no_spatial', variant not in ('no_temporal','no_spatial','no_interaction')]))
        if variant == 'no_moe':
            self.direct = nn.Linear(d,4)

    def encode(self, x):
        if self.variant == 'no_curve':
            x = x.clone()
            x[..., [26,27,54,55]] = 0
        values, mask = x.chunk(2,-1)
        valid = mask.bool().any(-1)
        s,b,_ = self.sizes
        if self.variant in ('futures_only','with_bond'):
            valid[:,:,:s] = False
        if self.variant in ('futures_only','with_stock'):
            valid[:,:,s:s+b] = False
        x = torch.cat((torch.where(mask.bool(),values,0.),mask),-1)
        tokens = torch.cat([f(part) for f,part in zip(self.encoders,x.split(self.sizes,2))],2)
        return zero(tokens,valid),valid

    def macro_history(self, x, valid):
        pieces = []
        for z,m,score in zip(x.split(self.sizes,2),valid.split(self.sizes,2),self.score):
            level = (z*masked_softmax(score(z).squeeze(-1),m,2)[...,None]).sum(2)
            count = m.sum(2,keepdim=True).clamp_min(1)
            mean = z.sum(2)/count
            variance = (zero(z-mean[:,:,None],m).square().sum(2)/count)
            pieces.extend([level,torch.where(variance>0,variance.clamp_min(1e-12).sqrt(),0.)])
        days = valid.any(2)
        h = zero(self.daily(torch.cat(pieces,-1)),days)
        if self.variant != 'no_transformer':
            bias = self.transformer.relative_bias(h)
            # Finite floor keeps an entirely missing prefix numerically safe.
            bias = bias.masked_fill(~days[:,None,None,:],-1e9)
            for layer in self.transformer.layers:
                h = zero(layer(h,bias),days)
        return h,days

    def forward(self, x, aux=False):
        v,c = self.variant,self.c
        tokens,valid = self.encode(x)
        b,t = x.shape[:2]
        ids = self.ids[-c:]
        empty = x.new_zeros(b,c,64)
        kl = x.new_zeros(())
        if v == 'no_temporal':
            macro = micro = empty
            regimes = x.new_full((b,t,self.dynamics.k),1/self.dynamics.k)
        else:
            h,days = self.macro_history(tokens,valid)
            z,regimes,kl = self.dynamics(h,days,tokens[:,:,-c:],valid[:,:,-c:],ids,v)
            last = (days*torch.arange(t,device=x.device)).amax(1)
            macro = self.macro(h[torch.arange(b,device=x.device),last])[:,None].expand(-1,c,-1)
            micro = empty if v=='no_micro' else zero(self.micro(z),valid[:,:,-c:].any(1))
        adj = None
        spatial = interaction = empty
        if v != 'no_spatial':
            nodes,adj = self.graph(tokens,valid,regimes[:,-1],self.ids,v)
            spatial = nodes[:,-c:]
            if v not in ('no_temporal','no_interaction'):
                time = self.fuse(torch.cat((macro,micro),-1))
                interaction = self.interaction(torch.cat((time,spatial,time*spatial),-1))
        bank = torch.stack((macro,micro,spatial,interaction),2)
        if v == 'no_moe':
            out = self.direct(bank.mean(2)+ids).transpose(1,2)
            weights = candidates = None
        else:
            candidates = torch.stack([head(z+ids) for head,z in zip(self.heads,bank.unbind(2))],-1)
            context = torch.cat((bank.flatten(2),ids.expand(b,-1,-1)),-1)
            if v == 'global_route':
                context = context.mean(1,keepdim=True).expand(-1,c,-1)
            periods = self.horizons
            if v == 'shared_horizon':
                periods = periods.mean(0).expand_as(periods)
            logits = self.route(torch.cat((context[:,:,None].expand(-1,-1,4,-1),
                                            periods.expand(b,c,-1,-1)),-1))
            weights = masked_softmax(torch.zeros_like(logits) if v=='uniform' else logits,self.active,-1)
            out = (weights*candidates).sum(-1).transpose(1,2)
        if aux:
            return out,dict(weights=weights,experts=candidates,regimes=regimes,
                            graph=adj,kl=kl,micro=micro)
        return out
