"""V3-only checkpoints. Model selection never consumes TEST metrics."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from cmgm_c4.common import checkpoint, read, restore_rng, rng_state, save, seed_all, sha
from cmgm_c4.training.train import make_optimizer
from st_v2 import experiment as v2
from st_v2.baselines import DEEP, SIMPLE
from st_v2.data import ROOT
from st_v2.model import STV2
from .model import STV3, ABLATIONS, EXPERTS


NAMES = ('full', *SIMPLE, 'ST_V2', *ABLATIONS, *DEEP)
LABELS = dict(full='ST V3 Full', **ABLATIONS)


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'实验配置、数据或代码已变化，不能混用结果。请换 --tag。文件 {path}')
    else:
        save(path,value)


def fit(model, data, name, folder, seed, args, scale):
    cfg = v2.settings(name,args)
    optimizer,scheduler = make_optimizer(model,cfg)
    count = data.count.to(args.device)
    size = len(data.split('train')[0])
    latest = folder/'latest.pt'
    start, best, epoch_best, weights = 1, float('inf'), 0, None
    if latest.exists():
        state = torch.load(latest,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['opt'])
        scheduler.load_state_dict(state['scheduler'])
        start, best, epoch_best = state['epoch']+1, state['best'], state['epoch_best']
        weights = state['weights']
        restore_rng(state['rng'])
        print(f'续跑 {name} seed={seed} 上次完成 epoch={start-1}',flush=True)
    for epoch in range(start,cfg['max_epochs']+1):
        if epoch-1-epoch_best >= cfg['patience']:
            break
        model.train()
        beta = model.dynamics.filter.set_epoch(epoch)
        # Keep the same date order across V3 ablations regardless of dropout calls.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed*10000+epoch)
            order = torch.randperm(size)
        origins,targets,valid = data.split('train')
        offsets = torch.arange(1-args.window,1)
        for rows in order.split(args.batch):
            if name == 'only5' and not valid[rows,1].any():
                continue
            x = data.x[origins[rows,None]+offsets].to(args.device)
            optimizer.zero_grad(set_to_none=True)
            raw, aux = model(x,aux=True)
            loss = v2.objective(raw,targets[rows].to(args.device,dtype=raw.dtype),
                                valid[rows].to(args.device),scale,count,size,name)
            loss = loss + beta*aux['kl']
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss in {name}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip_norm'],error_if_nonfinite=True)
            optimizer.step()
        score = v2.evaluate(model,data,name,'val',args.window,args,scale)['primary']
        scheduler.step(score)
        if score < best:
            best,epoch_best = score,epoch
            weights = {key:v.detach().cpu().clone() for key,v in model.state_dict().items()}
        checkpoint(latest,dict(model=model.state_dict(),opt=optimizer.state_dict(),
                   scheduler=scheduler.state_dict(),epoch=epoch,best=best,epoch_best=epoch_best,
                   weights=weights,rng=rng_state()))
        print(f'{name} seed={seed} epoch={epoch} VAL5={score:.9f} best={epoch_best} ({best:.9f})',flush=True)
    checkpoint(folder/'best.pt',dict(model=weights,epoch=epoch_best,scale=scale.cpu(),settings=cfg))


@torch.no_grad()
def diagnostics(model,data,split,args):
    """Statistics over forecast origins, not over overlapping within-window timesteps."""
    routes,states = [],[]
    model.eval()
    for x,_,_ in data.batches(split,args.window,args.batch,allow_test=args.test):
        _,a = model(x.to(args.device),aux=True)
        routes.append(a['weights'].cpu())
        states.append(a['regimes'][:,-1].cpu())
    w,p = torch.cat(routes).double(),torch.cat(states).double()
    return dict(experts=list(EXPERTS),regime_mean=p.mean(0).tolist(),
                regime_sd=p.std(0,unbiased=False).tolist(),
                transition=model.dynamics.filter.transition_matrix().cpu().tolist(),
                expert_mean=w.mean((0,1)).tolist(),
                expert_time_sd=w.std(0,unbiased=False).mean(0).tolist(),
                expert_product_sd=w.std(1,unbiased=False).mean(0).tolist())


def run_one(data,args,name,seed,folder,split):
    if name in SIMPLE or name in DEEP:
        return v2.run_one(data,args,name,seed,folder,split)
    folder.mkdir(parents=True,exist_ok=True)
    result_path = folder/f'{split}.json'
    best = folder/'best.pt'
    if result_path.exists():
        cached = read(result_path)
        if sha(best) != cached['checkpoint']:
            raise ValueError(f'Cached scores do not match {best}')
        return cached
    seed_all(seed)
    scale = data.scale.to(args.device,dtype=torch.float32)
    model = STV2(data.shape) if name=='ST_V2' else STV3(data.shape,name)
    model.to(args.device)
    if split == 'val' and not best.exists():
        if name == 'ST_V2':
            v2.train(model,data,name,folder,args.window,seed,args,scale)
        else:
            fit(model,data,name,folder,seed,args,scale)
    fingerprint = sha(best)
    if split == 'test' and fingerprint != read(folder/'val.json')['checkpoint']:
        raise ValueError(f'Frozen checkpoint mismatch: {best}')
    state = torch.load(best,map_location='cpu',weights_only=True)
    model.load_state_dict(state['model'])
    scores = v2.evaluate(model,data,name,split,args.window,args,scale)
    scores.update(seed=seed,model=name,checkpoint=fingerprint,best_epoch=state['epoch'])
    if name == 'full':
        scores['diagnostics'] = diagnostics(model,data,split,args)
    save(result_path,scores)
    return scores


def percentage(ref, full):
    return (ref-full)/ref*100 if ref>0 else float('nan')


def fmt(values, pct=False):
    if not np.isfinite(values).all():
        return '—'
    text = f'{np.mean(values):+.3f}' if pct else f'{np.mean(values):.9f}'
    if len(values)>1:
        text += ' ± ' + format(np.std(values,ddof=1),'.3f' if pct else '.9f')
    return text + ('%' if pct else '')


def report(rows,split,out):
    lines = [f'## {split.upper()} · {len(rows["full"])} seed(s)',
             '| 模型 | MAE1 | MAE5 | MAE10 | MAE20 | V3 相对误差降幅（5日） |',
             '|---|---:|---:|---:|---:|---:|']
    for name,results in rows.items():
        cols = [fmt([r['horizons'][h]['commodity_macro_MAE'] for r in results])
                if h in results[0]['horizons'] else '—' for h in ('1','5','10','20')]
        gains = [percentage(r['primary'],f['primary']) for r,f in zip(results,rows['full'])]
        lines.append('| '+' | '.join([LABELS.get(name,name),*cols,fmt(gains,True)])+' |')
    text = '\n'.join(lines)+'\n'
    (out/f'{split.upper()}.md').write_text(text,encoding='utf-8')
    print(text,flush=True)


def run(data,args,out):
    names = NAMES if args.suite else ('full',*SIMPLE)
    seeds = list(range(42,42+args.seed_count))
    protocol = v2.protocol(data,args)
    for path in Path(__file__).resolve().parent.glob('*.py'):
        protocol['software'][str(path.relative_to(ROOT))] = sha(path)
    protocol.update(seeds=seeds,names=list(names),model='ST V3')
    freeze(out/'protocol.json',protocol)
    print(f'每个种子 {len(names)} 个模型，seed={seeds}，按 VAL5 选择检查点。',flush=True)
    for split in (['val','test'] if args.test else ['val']):
        if split=='test':
            idx = data.panel.indices['test']
            arrays = data.panel.arrays
            digest = hashlib.sha256()
            for a in (data.x.numpy(),arrays['reference_dates'],arrays['labels'],arrays['label_valid_mask']):
                digest.update(a[idx].tobytes())
            freeze(out/'test_inputs.json',dict(sha=digest.hexdigest(),
                validation={str(p.relative_to(out)):sha(p) for p in out.glob('seed*/*/val.json')}))
        rows = {}
        for i,name in enumerate(names,1):
            rows[name] = []
            for j,seed in enumerate(seeds):
                prefix = f'{split.upper()} [{i}/{len(names)}] seed={seed} {name}'
                print(prefix,flush=True)
                row = run_one(data,args,name,seed,out/f'seed{seed}'/name,split)
                rows[name].append(row)
                gain = percentage(row['primary'],rows['full'][j]['primary'])
                print(f"{prefix} MAE5={row['primary']:.9f} V3 相对降幅={fmt([gain],True)}",flush=True)
        report(rows,split,out)
        save(out/f'{split}_complete.json',dict(seeds=seeds,models=list(names)))
