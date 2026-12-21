"""Five-day ST with a regime-aware nucleus gate over four V3 experts."""
import torch
from torch import nn
from torch.nn import functional as F
from st_v3.model import STV3, EXPERTS, ABLATIONS as OLD, zero

ABLATIONS = {k:v for k,v in OLD.items() if k not in ('only5','shared_horizon')}
ABLATIONS.update(dense='全专家软路由', no_route_loss='去路由监督', no_expert_loss='去专家监督',
                 no_ic='去 IC 损失', no_regime_gate='路由去显式状态', no_context='路由去波动率与专家预测')


def nucleus(prob, p):
    """Stable ties follow expert order. Keep the threshold-crossing expert."""
    if not 0 < p <= 1:
        raise ValueError('Expected 0 < top_p <= 1')
    if p == 1:
        return prob
    ordered, idx = prob.sort(dim=-1, descending=True, stable=True)
    previous = F.pad(ordered.cumsum(-1)[...,:-1], (1,0))
    kept = ordered.masked_fill(previous >= p, 0)
    return torch.zeros_like(prob).scatter(-1,idx,kept / kept.sum(-1,keepdim=True))


class STV4(STV3):
    def __init__(self, shape, variant='full', top_p=.70):
        super().__init__(shape,variant if variant in OLD else 'full')
        if variant != 'full' and variant not in ABLATIONS:
            raise ValueError(variant)
        # Mask the last two channels of each half here, bypassing V3's fixed indices.
        self.remove_curve = variant == 'no_curve'
        self.variant = 'full' if self.remove_curve else variant
        self.top_p = top_p
        del self.horizons
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
                                   for _ in EXPERTS)
        self.route = nn.Sequential(nn.Linear(330,128),nn.LayerNorm(128),nn.GELU(),
                                   nn.Dropout(.1),nn.Linear(128,64),nn.GELU(),nn.Linear(64,4))
        if variant == 'no_moe':
            self.direct = nn.Linear(64,1)
            del self.heads, self.route

    def encode(self, x):
        if self.remove_curve:
            x = x.clone()
            width = x.size(-1)//2
            x[...,width-2:width] = 0
            x[...,-2:] = 0
        return super().encode(x)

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
        info = dict(kl=kl, regimes=regimes, active=self.active)
        if v == 'no_moe':
            out = self.direct(bank.mean(2)+ids).squeeze(-1)
        else:
            experts = torch.cat([head(z+ids) for head,z in zip(self.heads,bank.unbind(2))],-1)
            # Detached context prevents experts manipulating the gate via their forecasts.
            values = experts.detach().masked_fill(~self.active,0.)
            mean = values.sum(-1,True)/self.active.sum()
            sd = (((values-mean).square()*self.active).sum(-1,True)/self.active.sum()).sqrt()
            span = (values.masked_fill(~self.active,-torch.inf).amax(-1,True)
                    - values.masked_fill(~self.active,torch.inf).amin(-1,True))
            extra = torch.cat((x[:,-1,-c:,9:10],values,sd,span),-1)
            if v == 'no_context':
                extra = torch.zeros_like(extra)
            state = regimes[:,-1,None].expand(-1,c,-1)
            if v == 'no_regime_gate':
                state = torch.zeros_like(state)
            features = torch.cat((bank.flatten(2),ids.expand(b,-1,-1),state,extra),-1)
            if v == 'global_route':
                features = features.mean(1,True).expand(-1,c,-1)
            logits = self.route(features)
            if v == 'uniform':
                logits = torch.zeros_like(logits)
            log_probs = F.log_softmax(logits.masked_fill(~self.active,-torch.inf),-1)
            probs = log_probs.exp()
            weights = probs if v in ('uniform','dense') else nucleus(probs,self.top_p)
            out = (weights*experts).sum(-1)
            info.update(weights=weights,experts=experts,log_probs=log_probs)
        return (out,info) if aux else out


def objective(raw, info, y, mask, scale, count, total, variant, beta, args):
    """Five-day decimal MAE; train-only scale converts dimensionless penalties."""
    def macro(err):
        return (((err*mask).sum(0)/count.clamp_min(1)).sum()/(count>0).sum())*(total/len(y))
    pred = raw*scale
    loss = macro((pred-y).abs()) + beta*info['kl']
    if variant != 'no_ic':
        n = mask.sum(-1,True).clamp_min(1)
        def center(x):
            return (x-(x*mask).sum(-1,True)/n)*mask
        a,b = center(pred),center(y)
        eligible = (n.squeeze(-1)>=3) & (b.norm(dim=-1)>1e-8)
        ic = F.cosine_similarity(a,b,dim=-1,eps=1e-6)
        loss = loss + args.ic_weight*scale.mean()*((1-ic)*eligible).sum()/eligible.sum().clamp_min(1)
    if 'experts' in info:
        active = info['active']
        errors = (info['experts'][...,active]*scale[:,None]-y[...,None]).abs()
        if variant != 'no_expert_loss':
            loss = loss + args.expert_weight*macro(errors.mean(-1))
        if variant not in ('uniform','no_route_loss'):
            target = F.log_softmax(-errors.detach()/(args.tau*scale[:,None]),-1)
            kl = (target.exp()*(target-info['log_probs'][...,active])).sum(-1)
            loss = loss + args.route_weight*macro(kl*scale)
    return loss
