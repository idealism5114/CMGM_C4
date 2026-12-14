"""Window-aware adaptations of the repository graph baselines for ST V2."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from cmgm_c4.baselines.msgnet import ScaleGraph, ScaleAttention, sample_fft
from cmgm_c4.baselines.crossgnn import CrossGraphPropagation
from cmgm_c4.baselines.graph_wavenet import GraphWaveNetCore, WaveLayer


def dilations(window, kernel):
    # Successive filters cover every lag from 0 through the earliest input.
    field = 1
    step = 1
    while field < window:
        yield step
        field += (kernel - 1) * step
        step *= 2


class FullWaveNet(GraphWaveNetCore):
    def __init__(self, nodes, features, window):
        super().__init__(nodes, features)
        # Keep eight residual blocks, with dense lag coverage through day 60.
        rates = [1, 2, 4, 8, 16, 32, 1, 2]
        if window > 1 + sum(rates):
            raise ValueError('Unsupported history length')
        self.layers = nn.ModuleList(WaveLayer(d) for d in rates)
        self.receptive_field = 1 + sum(rates)


class MSGNetCore(nn.Module):
    def __init__(self,num_nodes, window):
        super().__init__();self.window=window;self.top_k=3;self.num_nodes=num_nodes
        heads = 8
        self.width = max(32, math.ceil(num_nodes / heads) * heads)
        width = self.width
        # Canonical value embedding and absolute positions, no timestamp covariates.
        self.embedding=nn.Conv1d(num_nodes,width,3,padding=1,padding_mode='circular',bias=False)
        nn.init.kaiming_normal_(self.embedding.weight,mode='fan_in',nonlinearity='leaky_relu')
        pos=torch.arange(self.window).float()[:,None];freq=torch.exp(torch.arange(0,width,2)*(-math.log(10000.)/width))
        pe=torch.zeros(self.window,width);pe[:,0::2]=torch.sin(pos*freq);pe[:,1::2]=torch.cos(pos*freq)
        self.register_buffer('position',pe);self.dropout=nn.Dropout(.1)
        self.graphs=nn.ModuleList([ScaleGraph(num_nodes,width) for _ in range(3)])
        for graph in self.graphs:
            graph.end = nn.Conv2d(32, window, (1, window))
        self.attentions=nn.ModuleList([ScaleAttention(width,heads) for _ in range(3)])
        self.norm=nn.LayerNorm(width);self.output_projection=nn.Linear(width,num_nodes)
        self.horizon_head=nn.Linear(self.window,4);self.output_dropout=nn.Dropout(.1)

    def forward(self,x):
        if x.shape[1:]!=(self.window,self.num_nodes):raise ValueError(f'MSGNet expects B,{self.window},{self.num_nodes}')
        width = self.width
        h=self.dropout(self.embedding(x.transpose(1,2)).transpose(1,2)+self.position)
        frequencies,amplitudes=sample_fft(h,self.top_k);periods=torch.div(self.window,frequencies,rounding_mode='floor')
        paths=[]
        for rank,(graph,attention) in enumerate(zip(self.graphs,self.attentions)):
            g=graph(h);result=torch.zeros_like(g)
            # Batch grouping is solely an execution optimization; each sample selects its own periods.
            for period in torch.unique(periods[:,rank]).tolist():
                indices=torch.where(periods[:,rank]==period)[0];group=g.index_select(0,indices)
                length=math.ceil(self.window/period)*period;group=F.pad(group,(0,0,0,length-self.window))
                v=attention(group.reshape(-1,period,width)).reshape(len(indices),length,width)[:,:self.window]
                result=result.index_copy(0,indices,v)
            paths.append(result)
        weights=amplitudes.softmax(-1)
        encoded=self.norm(h+(torch.stack(paths,-1)*weights[:,None,None,:]).sum(-1))
        nodes=self.output_projection(encoded).transpose(1,2)
        prediction=self.output_dropout(self.horizon_head(nodes)).transpose(1,2)
        self.last=dict(frequencies=frequencies.detach(),periods=periods.detach(),scale_weights=weights.detach(),fft_amplitudes=amplitudes.detach())
        return prediction


class CrossGNNCore(nn.Module):
    def __init__(self,num_nodes, window):
        super().__init__();self.window=window;self.span=2*window;self.num_nodes=num_nodes;self.anti_ood=False;self.scale_number=4;self.tk=10
        self.timevec1=nn.Parameter(torch.randn(self.span,1));self.timevec2=nn.Parameter(torch.randn(1,self.span))
        self.nodevec1=nn.Parameter(torch.randn(num_nodes,1));self.nodevec2=nn.Parameter(torch.randn(1,num_nodes))
        self.start=nn.Linear(1,8);self.time_graph=CrossGraphPropagation('time');self.variable_graph=CrossGraphPropagation('variable')
        self.refine=nn.Linear(16,1);self.dropout=nn.Dropout(.05);self.horizon_head=nn.Linear(self.window,4)

    def variable_adjacency(self):
        scores=F.relu(self.nodevec1@self.nodevec2)
        positive=scores>=scores.topk(3,dim=-1).values[:,-1:]
        negative=scores<=scores.kthvalue(3,dim=-1).values[:,None]
        # Official signed construction: positive softmax(score), negative softmax(1/(score+1)).
        pos=scores.masked_fill(~positive,-torch.inf).softmax(-1)
        neg=(1/(scores+1)).masked_fill(~negative,-torch.inf).softmax(-1)
        return pos-neg

    def time_adjacency(self,periods):
        scores=F.relu(self.timevec1@self.timevec2);masks=[]
        for row in periods.tolist():
            mask=torch.ones_like(scores,dtype=torch.bool);start=0
            for period in row:
                end=min(self.span,start+self.window//period);length=end-start
                if length<=0:break
                k=min(length,max(self.tk//period,5));block=scores[:,start:end]
                mask[:,start:end]=block<block.topk(k,dim=-1).values[:,-1:];start=end
                if start==self.span:break
            # Padded slots follow reference logic and remain valid zero-valued observed-window slots.
            mask[:,start:]=False
            indices=torch.arange(self.span-1,device=scores.device)
            mask[indices,indices+1]=False;mask[indices+1,indices]=False
            masks.append(mask)
        # Reference column normalization: for each destination normalize across source time nodes.
        return scores.unsqueeze(0).masked_fill(torch.stack(masks),-torch.inf).softmax(dim=1)

    def multiscale(self,x,periods):
        samples=[]
        for i,row in enumerate(periods.tolist()):
            views=[F.avg_pool1d(x[i:i+1].transpose(1,2),p,stride=p).transpose(1,2) for p in row]
            combined=torch.cat(views,1)[:,:self.span]
            samples.append(F.pad(combined,(0,0,0,self.span-combined.shape[1])))
        return torch.cat(samples,0)

    def forward(self,x):
        if x.shape[1:]!=(self.window,self.num_nodes):raise ValueError(f'CrossGNN expects B,{self.window},{self.num_nodes}')
        frequencies,amplitudes=sample_fft(x,self.scale_number)
        periods=torch.cat([torch.ones_like(frequencies[:,:1]),torch.div(self.window+frequencies-1,frequencies,rounding_mode='floor')],1)
        multiscale=self.multiscale(x,periods);time_a=self.time_adjacency(periods);var_a=self.variable_adjacency()
        origin=self.start(multiscale.unsqueeze(-1));h=origin+self.time_graph(origin,time_a)
        h=h+self.variable_graph(h,var_a)
        states=self.dropout(self.refine(torch.cat([origin,h],-1)).squeeze(-1))[:,:self.window]
        self.last=dict(frequencies=frequencies.detach(),periods=periods.detach(),multi_scale=multiscale.detach(),
                       time_adjacency=time_a.detach(),variable_adjacency=var_a.detach(),fft_amplitudes=amplitudes.detach())
        return self.horizon_head(states.transpose(1,2)).transpose(1,2)
