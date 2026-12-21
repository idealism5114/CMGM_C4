"""Independent single-output forecasts, fixed historical input and seed order."""
from copy import copy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .experiment import ROOT, v2, sha, save, freeze, run_one, percentage, fmt

DAYS = (5,10,15,20,25,30)
MODELS = ('full','Zero','Median')


def labels(panel, split, h):
    # Slice first: a target can never touch the next partition.
    idx = panel.indices[split]
    def load(name):
        a = np.load(panel.directory/f'futures_{name}.npy',mmap_mode='r')[idx]
        if a.shape != (len(idx),len(panel.targets)):
            raise ValueError(f'Wrong futures {name} axes')
        return a
    level, segment, daily = map(load, ('index','segment','daily_return'))
    y = np.zeros(level.shape,dtype=np.float64)
    valid = np.zeros(level.shape,dtype=bool)
    valid[:-h] = (segment[:-h]>=0) & (segment[:-h]==segment[h:])
    ok = valid[:-h]
    y[:-h][ok] = level[h:][ok]/level[:-h][ok]-1.
    path = np.lib.stride_tricks.sliding_window_view(daily[1:],h,axis=0)
    compounded = np.prod(1+path,axis=-1)-1
    np.testing.assert_array_equal(ok,np.isfinite(compounded))
    np.testing.assert_allclose(y[:-h][ok],compounded[ok],rtol=1e-10,atol=1e-12)
    if h in panel.horizons:
        k = panel.horizons.index(h)
        np.testing.assert_array_equal(valid,panel.arrays['label_valid_mask'][idx,:,k])
        np.testing.assert_allclose(y,panel.arrays['labels'][idx,:,k],rtol=0,atol=1e-12)
    # Retain the original V4 date order, including masked tail rows, for matched batches.
    keep = panel.arrays['label_valid_mask'][idx].any(axis=(1,2))
    if valid[~keep].any():
        raise ValueError('Missing origin')
    return (torch.tensor(idx[keep]),torch.tensor(y[keep,None,:]),torch.tensor(valid[keep,None,:]))


def common_targets(panel):
    # Lock the universe using TRAIN only. Longer paths require all daily links.
    keep = torch.stack([labels(panel,'train',h)[2].any(0)[0] for h in DAYS]).all(0)
    if not keep.any():
        raise ValueError('No trainable targets')
    return keep


def view(base,h,keep,test=False):
    data = copy(base)
    data.horizon, data.target_col = h,0
    data.cache = {s:labels(base.panel,s,h) for s in (('train','val','test') if test else ('train','val'))}
    for split,(_,y,m) in data.cache.items():
        if not m[:,:,keep].any(0).all():
            raise ValueError(f'{split} {h}d missing selected commodity')
        m[:,:,~keep] = False
        y[:,:,~keep] = 0
    _,y,m = data.cache['train']
    a = np.where(m,y,np.nan)
    a[...,~keep.numpy()] = 0.  # unused slots are masked in all losses and scores
    data.scale = torch.from_numpy(np.nanstd(a,axis=0)).clamp_min(1e-5)
    data.median = torch.from_numpy(np.nanmedian(a,axis=0))
    data.count = m.sum(0)
    return data


def summary(rows,out,split):
    lines = [f'## {split.upper()} · ST V4 · 56 inputs · 60-day history',
             '| Days | N | MAE | RMSE | DA% | IC | Rank IC | ICIR | Rank ICIR | vs Zero | vs Median |',
             '|---|'+'---:|'*10]
    for h in DAYS:
        subset = [r for r in rows if r['days']==h]
        cols = [fmt([r[k] if r[k] is not None else np.nan for r in subset],k.endswith('_pct'))
                for k in ('MAE','RMSE','DA','IC','RankIC','ICIR','RankICIR','vs_Zero_pct','vs_Median_pct')]
        lines.append('| '+' | '.join([str(h),str(subset[0]['n']),*cols])+' |')
    text = '\n'.join(lines)+'\n'
    (out/f'{split.upper()}.md').write_text(text,encoding='utf-8')
    pd.DataFrame(rows).to_csv(out/f'{split.upper()}.csv',index=False)
    print(text,flush=True)


def sweep(base,args,out):
    if base.shape['features']!=56:
        raise ValueError('Requires 56 inputs')
    seeds = list(range(42,42+args.seed_count))
    keep = common_targets(base.panel)
    targets = np.asarray(base.panel.targets)
    print('预测品种数',int(keep.sum()),'仅输入',targets[~keep.numpy()].tolist(),flush=True)
    cfg = v2.protocol(base,args)
    cfg['forecast_targets'] = targets[keep.numpy()].tolist()
    for path in [*(ROOT/'st_v4').glob('*.py'),*(ROOT/'st_v3').glob('*.py'),ROOT/'tools/score_st_v3.py']:
        cfg['software'][str(path.relative_to(ROOT))] = sha(path)
    cfg.update(days=list(DAYS),seeds=seeds,models=list(MODELS),features=base.feature_names,
               settings={k:getattr(args,k) for k in ('top_p','tau','expert_weight','route_weight','ic_weight')})
    freeze(out/'protocol.json',cfg)
    for split in (['val','test'] if args.test else ['val']):
        if split=='test':
            idx = base.panel.indices['test']
            digest = hashlib.sha256()
            for a in (base.x.numpy(),base.panel.arrays['reference_dates']):
                digest.update(a[idx].tobytes())
            freeze(out/'test_inputs.json',dict(sha=digest.hexdigest(),
                validation={str(p.relative_to(out)):sha(p) for p in out.glob('h*/seed*/*/val.json')}))
        rows = []
        for h in DAYS:
            data = view(base,h,keep,test=split=='test')
            folder = out/f'h{h:02d}'
            for part,tensors in data.cache.items():
                d = hashlib.sha256()
                for tensor in tensors:
                    d.update(tensor.numpy().tobytes())
                freeze(folder/f'{part}_labels.json',dict(days=h,sha=d.hexdigest(),n=int(tensors[-1].sum())))
            for seed in seeds:
                print(f'{split.upper()} {h}日 seed={seed}',flush=True)
                results = {name:run_one(data,args,name,seed,folder/f'seed{seed}'/name,split)
                           for name in MODELS}
                full = results['full']
                row = dict(days=h,seed=seed,MAE=full['primary'],
                           **{k:full[k] for k in ('n','RMSE','DA','IC','RankIC','ICIR','RankICIR')})
                for name in MODELS[1:]:
                    ref = results[name]['primary']
                    row[name+'_MAE'] = ref
                    row['vs_'+name+'_pct'] = percentage(ref,row['MAE'])
                rows.append(row)
                print(f"{h}日 MAE={row['MAE']:.9f} vs Zero={row['vs_Zero_pct']:+.3f}% vs Median={row['vs_Median_pct']:+.3f}%",flush=True)
        summary(rows,out,split)
        save(out/f'{split}_complete.json',dict(days=list(DAYS),seeds=seeds))
