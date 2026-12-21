"""V4-only checkpoints. Model selection never consumes TEST metrics."""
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
from .model import STV4, objective, ABLATIONS, EXPERTS


from st_v3.model import STV3
from st_v2.baselines import Control, ridge
from tools.score_st_v3 import daily_stats
import pandas as pd

NAMES = ('full', *SIMPLE, 'ST_V2','V3_only5', *ABLATIONS, *DEEP)
LABELS = dict(full='ST V4 Full', **ABLATIONS)


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'实验配置、数据或代码已变化，不能混用结果。请换 --tag。文件 {path}')
    else:
        save(path,value)


def fit(model, data, name, folder, window, seed, args, scale):
    cfg = v2.settings(name,args)
    if cfg['scheduler']=='type3':
        opt, _ = make_optimizer(model,dict(cfg,scheduler='constant'))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt,lambda epoch: .9**max(0,epoch-3))
    else:
        opt, scheduler = make_optimizer(model,cfg)
    latest = folder/'latest.pt'
    col = getattr(data,'target_col',1)
    count = data.count[col].to(args.device)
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
        origins,targets,valid = data.split('train')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed*10000+epoch)
            order = torch.randperm(total)
        beta = model.dynamics.filter.set_epoch(epoch) if isinstance(model,STV3) else 0.
        for rows in order.split(effective):
            if not valid[rows,col].any():
                continue
            for ids in rows.split(args.batch):
                x = data.x[origins[ids,None]+torch.arange(1-window,1)].to(args.device)
                y = targets[ids,col].to(args.device,dtype=x.dtype)
                mask = valid[ids,col].to(args.device)
                if isinstance(model,STV4):
                    raw,info = model(x,aux=True)
                    loss = objective(raw,info,y,mask,scale,count,total,name,beta,args)
                else:
                    if isinstance(model,STV3):
                        raw,info = model(x,aux=True)
                    else:
                        raw,info = model(x),dict(kl=0.)
                    error = (raw[:,1]*scale-y).abs()
                    loss = ((error*mask).sum(0)/count).mean()*(total/len(ids)) + beta*info['kl']
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite loss: {name}')
                (loss * (len(ids)/len(rows))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.get('grad_clip_norm') or float('inf'),
                                           error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if cfg['scheduler']=='transformer_warmup':
                scheduler.step()
        metric = evaluate(model,data,name,'val',args,scale)['primary']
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
        print(f'seed={seed} {name} epoch={epoch} VAL{getattr(data,"horizon",5)}={metric:.9f} best={best_epoch}',flush=True)
    model.load_state_dict(state)
    checkpoint(folder/'best.pt',dict(model=state,epoch=best_epoch,scale=scale.cpu(),settings=cfg))


@torch.no_grad()
def evaluate(model,data,name,split,args,scale,folder=None):
    ids,y,m = data.split(split,allow_test=args.test)
    col = getattr(data,'target_col',1)
    y,m = y[:,col].numpy(),m[:,col].numpy()
    routes = []
    if name == 'Zero':
        pred = np.zeros_like(y)
    elif name == 'Median':
        pred = np.broadcast_to(data.median[col].numpy(),y.shape)
    elif name == 'Ridge':
        pred = ridge(data,args.window)(ids)[:,1]
    else:
        model.eval()
        parts = []
        for x,_,_ in data.batches(split,args.window,args.batch,allow_test=args.test):
            x = x.to(args.device)
            if isinstance(model,STV4):
                raw,info = model(x,aux=True)
                if folder and 'weights' in info:
                    routes.append(info['weights'].cpu())
            else:
                raw = model(x)[:,1]
            parts.append((raw*scale).cpu())
        pred = torch.cat(parts).numpy().astype(float)
    selected = data.count[col].numpy()>0
    if not np.isfinite(pred[m]).all() or not np.array_equal(m.any(0),selected):
        raise ValueError('Invalid predictions or missing commodity')
    err = np.where(m,pred-y,0.)
    result = dict(primary=float((np.abs(err).sum(0)[selected]/m.sum(0)[selected]).mean()))
    if folder is None:
        return result
    dates = data.panel.arrays['reference_dates'][ids.numpy()]
    stats,daily = daily_stats(pred,y,m,dates)
    result.update({k:float(v) if np.isfinite(v) else None for k,v in stats.items()})
    result.update(RMSE=float(np.sqrt(np.mean(err[m]**2))),
                  DA=float(100*np.mean(np.sign(pred[m])==np.sign(y[m]))),n=int(m.sum()))
    t,c = np.nonzero(m)
    frame = pd.DataFrame(dict(date=dates[t],target=np.asarray(data.panel.targets)[c],
                              prediction=pred[m],actual=y[m]))
    if routes:
        w = torch.cat(routes).numpy()[m]
        counts = (w>0).sum(-1)
        result['routing'] = dict(mean_k=float(counts.mean()),
            k_pct=[float(100*np.mean(counts==k)) for k in range(1,5)],
            mean_weights=dict(zip(EXPERTS,w.mean(0,dtype=float).tolist())))
        frame['k'] = counts
        frame[list(EXPERTS)] = w
    daily.to_csv(folder/f'{split}_daily.csv',index=False)
    frame.to_csv(folder/f'{split}_predictions.csv.gz',index=False)
    return result


def run_one(data,args,name,seed,folder,split):
    folder.mkdir(parents=True,exist_ok=True)
    path,best = folder/f'{split}.json',folder/'best.pt'
    if path.exists():
        result = read(path)
        if name not in SIMPLE and result['checkpoint']!=sha(best):
            raise ValueError(f'Checkpoint mismatch: {best}')
        return result
    seed_all(seed)
    scale = data.scale[getattr(data,'target_col',1)].to(args.device,dtype=torch.float32)
    model = None
    if name not in SIMPLE:
        if name in DEEP:
            model = Control(name,data.shape,args.window)
        elif name == 'ST_V2':
            model = STV2(data.shape)
        elif name == 'V3_only5':
            model = STV3(data.shape,'only5')
        else:
            model = STV4(data.shape,name,args.top_p)
        model.to(args.device)
        if split=='val' and not best.exists():
            fit(model,data,name,folder,args.window,seed,args,scale)
        if split=='test' and sha(best)!=read(folder/'val.json')['checkpoint']:
            raise ValueError(f'Frozen checkpoint mismatch: {best}')
        model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True)['model'])
    result = evaluate(model,data,name,split,args,scale,folder)
    result.update(seed=seed,model=name,checkpoint=sha(best) if model is not None else None)
    save(path,result)
    return result


def report(rows,split,out):
    lines = [f'## {split.upper()} · 5日 · {len(rows["full"])} seed(s)',
             '| 模型 | MAE | RMSE | DA% | IC | Rank IC | ICIR | Rank ICIR | Full MAE降幅 |',
             '|---|'+'---:|'*8]
    records = []
    for name,results in rows.items():
        gains = [percentage(r['primary'],f['primary']) for r,f in zip(results,rows['full'])]
        cols = [fmt([r[k] if r[k] is not None else np.nan for r in results])
                for k in ('primary','RMSE','DA','IC','RankIC','ICIR','RankICIR')]
        lines.append('| '+' | '.join([LABELS.get(name,name),*cols,fmt(gains,True)])+' |')
        records.extend(dict(r,Full_MAE_gain_pct=g) for r,g in zip(results,gains))
    for r in rows['full']:
        lines.append(f"seed={r['seed']} Full 路由统计 {r['routing']}")
    text = '\n'.join(lines)+'\n'
    (out/f'{split.upper()}.md').write_text(text,encoding='utf-8')
    pd.DataFrame(records).to_csv(out/f'{split.upper()}.csv',index=False)
    print(text,flush=True)


def percentage(ref, full):
    return (ref-full)/ref*100 if ref>0 else float('nan')


def fmt(values, pct=False):
    if not np.isfinite(values).all():
        return '—'
    text = f'{np.mean(values):+.3f}' if pct else f'{np.mean(values):.9f}'
    if len(values)>1:
        text += ' ± ' + format(np.std(values,ddof=1),'.3f' if pct else '.9f')
    return text + ('%' if pct else '')


def run(data,args,out):
    names = NAMES if args.suite else ('full',*SIMPLE)
    seeds = list(range(42,42+args.seed_count))
    protocol = v2.protocol(data,args)
    if hasattr(data,'feature_names'):
        protocol['feature_names'] = data.feature_names
    for path in Path(__file__).resolve().parent.glob('*.py'):
        protocol['software'][str(path.relative_to(ROOT))] = sha(path)
    for path in [*(ROOT/'st_v3').glob('*.py'),ROOT/'tools/score_st_v3.py']:
        protocol['software'][str(path.relative_to(ROOT))] = sha(path)
    protocol['routing_loss'] = {k:getattr(args,k) for k in
                                ('top_p','tau','expert_weight','route_weight','ic_weight')}
    print(protocol['routing_loss'],flush=True)
    protocol.update(seeds=seeds,names=list(names),model='ST V4')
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
                print(f"{prefix} MAE5={row['primary']:.9f} V4 相对降幅={fmt([gain],True)}",flush=True)
        report(rows,split,out)
        save(out/f'{split}_complete.json',dict(seeds=seeds,models=list(names)))
