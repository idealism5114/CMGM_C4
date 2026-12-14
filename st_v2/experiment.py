"""Fit on TRAIN, select by VAL5, then optionally score all frozen models on TEST."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from cmgm_c4.common import (checkpoint, read, restore_rng, rng_state, runtime_hashes,
                            save, seed_all, sha)
from cmgm_c4.evaluation.metrics import population
from cmgm_c4.training.train import make_optimizer
from .baselines import Control, DEEP, SIMPLE, TRAINABLE, ridge
from .data import ROOT
from .model import STV2, ABLATIONS


def protocol(data, args):
    files = list(Path(__file__).parent.glob('*.py')) + list((ROOT/'configs/baselines').glob('*.json'))
    digest = hashlib.sha256()
    end = data.panel.indices['val'][-1]+1
    digest.update(data.x[:end].contiguous().numpy().data)
    return dict(data=data.panel.training_audit(), features_sha=digest.hexdigest(),
                software={**runtime_hashes(),**{str(p.relative_to(ROOT)):sha(p) for p in files}},
                batch=args.batch, epochs=args.epochs, window=args.window,
                curve_coverage=data.coverage, shape=data.shape)


# Upstream CLI defaults. See README for sources and task-specific adaptations.
EXTRA = {
    'DLinear': dict(lr=1e-4,batch_size=32,max_epochs=10,patience=3,scheduler='type1'),
    'iTransformer': dict(lr=1e-4,batch_size=32,max_epochs=10,patience=3,scheduler='type1'),
    'PatchTST': dict(lr=1e-4,batch_size=128,max_epochs=100,patience=100,scheduler='type3'),
}


def settings(name,args):
    if name in EXTRA:
        cfg = dict(optimizer='Adam', weight_decay=0., grad_clip_norm=None, **EXTRA[name])
    elif name in TRAINABLE:
        cfg = read(ROOT/'configs/baselines'/f'{name}.json')['train']
    else:
        cfg = dict(optimizer='Adam',lr=.001,weight_decay=1e-5,scheduler='plateau',
                   scheduler_factor=.5,scheduler_patience=3,patience=10,
                   grad_clip_norm=1.,batch_size=args.batch,max_epochs=80)
    if args.epochs:
        cfg['max_epochs'] = min(args.epochs,cfg['max_epochs'])
    return cfg


def objective(raw, y, mask, scale, count, total, name):
    # Inverse TRAIN counts give each commodity equal weight over a complete epoch.
    weights = raw.new_tensor([.15,.55,.15,.15])
    if name=='only5':
        weights = raw.new_tensor([0.,1.,0.,0.])
    if name=='equal_loss':
        weights.fill_(.25)
    error = (raw*scale - y).abs()
    if name=='scaled_loss':
        error = error/scale
    return ((error*mask).sum(0)/count).mean(-1).dot(weights) * (total/len(raw))


@torch.no_grad()
def evaluate(model, data, name, split, window, args, scale, diagnostics=False):
    routes = []
    ids,y,m = data.split(split,allow_test=args.test)
    if name=='Zero':
        pred = np.zeros_like(y.numpy())
    elif name=='Median':
        pred = np.broadcast_to(data.median.numpy(),y.shape)
    elif name=='Ridge':
        pred = model(ids)
    else:
        model.eval()
        parts = []
        for x,_,_ in data.batches(split,window,args.batch,allow_test=args.test):
            if diagnostics and name == 'full':
                out, weights, _, _ = model(x.to(args.device), aux=True)
                routes.append(weights.cpu())
            else:
                out = model(x.to(args.device))
            parts.append((out*scale).cpu())
        pred = torch.cat(parts).numpy()
    scores = population(pred,y.numpy(),m.numpy())
    if routes:
        routes = torch.cat(routes).double()
        scores['routing'] = dict(
            experts=['spatial','short','long'],
            mean_by_horizon=routes.mean((0,1)).tolist(),
            mean_time_sd_by_horizon=routes.std(0,unbiased=False).mean(0).tolist(),
            mean_product_sd_by_horizon=routes.std(1,unbiased=False).mean(0).tolist())
    scores['primary_name'] = split.upper()+'_5D_COMMODITY_MACRO_MAE'
    if name=='only5':
        scores['horizons'] = {'5':scores['horizons']['5']}
        scores['per_commodity'] = [r for r in scores['per_commodity'] if r['horizon']==5]
        scores.pop('four_horizon_prediction_Huber_sum')
    return scores


def train(model, data, name, folder, window, seed, args, scale):
    cfg = settings(name,args)
    if cfg['scheduler']=='type3':
        opt, _ = make_optimizer(model,dict(cfg,scheduler='constant'))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt,lambda epoch: .9**max(0,epoch-3))
    else:
        opt, scheduler = make_optimizer(model,cfg)
    latest = folder/'latest.pt'
    count = data.count.to(args.device)
    total = len(data.split('train')[0])
    start,best,best_epoch,state = 1,float('inf'),0,None
    if latest.exists():
        saved = torch.load(latest,map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
        if scheduler:
            scheduler.load_state_dict(saved['scheduler'])
        restore_rng(saved['rng'])
        start = saved['epoch']+1
        best,best_epoch,state = saved['best'],saved['best_epoch'],saved['state']
    for epoch in range(start,cfg['max_epochs']+1):
        if cfg['patience'] and epoch-1-best_epoch >= cfg['patience']:
            break
        model.train()
        opt.zero_grad(set_to_none=True)
        effective = cfg['batch_size']
        # Preserve the configured optimizer batch while bounding activation memory.
        batches = data.batches('train',window,effective,shuffle=True)
        for x,y,m in batches:
            if name=='only5' and not m[:,1].any():
                continue
            for i in range(0,len(x),args.batch):
                sl = slice(i,i+args.batch)
                raw = model(x[sl].to(args.device))
                loss = objective(raw,y[sl].to(args.device,dtype=raw.dtype),
                                 m[sl].to(args.device),scale,count,total,name)
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite loss: {name}')
                (loss * (len(raw)/len(x))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.get('grad_clip_norm') or float('inf'),
                                           error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if cfg['scheduler']=='transformer_warmup':
                scheduler.step()
        metric = evaluate(model,data,name,'val',window,args,scale)['primary']
        if cfg['scheduler']=='plateau':
            scheduler.step(metric)
        elif cfg['scheduler'] in ('type1','type3'):
            scheduler.step()
        if metric < best:
            best,best_epoch = metric,epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        checkpoint(latest,dict(model=model.state_dict(),opt=opt.state_dict(),rng=rng_state(),
                               scheduler=scheduler.state_dict() if scheduler else None,
                               epoch=epoch,best=best,best_epoch=best_epoch,state=state))
        print(f'seed={seed} {name} epoch={epoch} VAL5={metric:.9f} best={best_epoch}',flush=True)
    model.load_state_dict(state)
    checkpoint(folder/'best.pt',dict(model=state,epoch=best_epoch,scale=scale.cpu(),settings=cfg))


def run_one(data, args, name, seed, folder, split):
    folder.mkdir(parents=True,exist_ok=True)
    target = folder/f'{split}.json'
    if target.exists():
        cached = read(target)
        if name not in SIMPLE and sha(folder/'best.pt') != cached['checkpoint']:
            raise ValueError(f'Cached metrics no longer match model: {folder}')
        return cached
    seed_all(seed)
    w = int(name[-2:]) if name.startswith('window') else args.window
    scale = data.scale.to(args.device,dtype=torch.float32)
    model = None
    best = folder/'best.pt'
    if name=='Ridge':
        model = ridge(data,w)
    elif name not in SIMPLE:
        model = Control(name,data.shape,w) if name in DEEP else STV2(data.shape,name)
        model.to(args.device)
        if split=='val' and not best.exists():
            train(model,data,name,folder,w,seed,args,scale)
        if split=='test' and sha(best)!=read(folder/'val.json')['checkpoint']:
            raise ValueError(f'Frozen checkpoint changed: {folder}')
        model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True)['model'])
    result = evaluate(model,data,name,split,w,args,scale,diagnostics=True)
    result.update(seed=seed,model=name,window=w,checkpoint=sha(best) if best.exists() else None)
    save(target,result)
    return result


def report(rows, split, path):
    def fmt(a, pct=False):
        precision = '+.3f' if pct else '.9f'
        res = format(np.mean(a),precision)
        if len(a)>1:
            res += ' ± ' + format(np.std(a,ddof=1),precision.lstrip('+'))
        return res + ('%' if pct else '')
    full = np.array([r['primary'] for r in rows['full']])
    lines = [f'## {split.upper()} · {len(full)} seed(s)',
             '| 模型 | MAE1 | MAE5 | MAE10 | MAE20 | ST V2 相对误差降幅（5日） |',
             '|---|---:|---:|---:|---:|---:|']
    for name,results in rows.items():
        values = np.array([r['primary'] for r in results])
        cols = [fmt([r['horizons'][h]['commodity_macro_MAE'] for r in results])
                if h in results[0]['horizons'] else '—' for h in ('1','5','10','20')]
        gain = fmt(100*(values-full)/values,True) if np.all(values>0) else '—'
        lines.append('| '+' | '.join([name,*cols,gain])+' |')
    content = '\n'.join(lines)+'\n'
    path.write_text(content)
    print(content,flush=True)


def run(data, args, out):
    names = ['full',*SIMPLE]
    if args.suite:
        names.extend([*ABLATIONS,*DEEP])
    seeds = list(range(42,42+args.seed_count))
    config = dict(protocol(data,args),names=names,seeds=seeds)
    def freeze(path, value):
        if path.exists() and read(path)!=value:
            raise ValueError(f'Run signature changed at {path}. Use a new --tag.')
        save(path,value)
    freeze(out/'protocol.json',config)
    for split in (['val','test'] if args.test else ['val']):
        if split=='test':
            a = data.panel.arrays
            digest = hashlib.sha256()
            idx = data.panel.indices['test']
            for v in (data.x.numpy(),a['reference_dates'],a['labels'],a['label_valid_mask']):
                digest.update(v[idx].tobytes())
            freeze(out/'test_inputs.json',dict(sha=digest.hexdigest(),
                validation={str(p.relative_to(out)):sha(p) for p in out.glob('seed*/*/val.json')}))
        rows = {}
        for name in names:
            rows[name] = []
            for seed in seeds:
                print(f'{split} seed={seed} {name} ...',flush=True)
                folder = out/f'seed{seed}'/name
                row = run_one(data,args,name,seed,folder,split)
                rows[name].append(row)
                print(f"{split} seed={seed} {name} MAE5={row['primary']:.9f}",flush=True)
        report(rows,split,out/f'{split.upper()}.md')
        save(out/f'{split}_complete.json',dict(seeds=seeds,models=names))
