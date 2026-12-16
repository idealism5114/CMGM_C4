"""Replay completed ST V3 TEST suites. No training or writes to original run files."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from cmgm_c4.common import read, seed_all, sha, save
from cmgm_c4.evaluation.metrics import HORIZONS, population
from st_v2.baselines import Control, DEEP, SIMPLE, ridge
from st_v2.data import Data
from st_v3 import experiment as v3

METRICS = ['MAE','RMSE','DA_pct','IC','RankIC','ICIR','RankICIR','Full_MAE_gain_pct']


def correlation(a, b):
    # Row-wise, pairwise mask already applied. Exact ties get average ranks.
    valid = a.notna() & b.notna()
    a, b = a.where(valid), b.where(valid)
    eligible = (valid.sum(axis=1) >= 2) & (a.max(axis=1) > a.min(axis=1)) & (b.max(axis=1) > b.min(axis=1))
    x = a.sub(a.mean(axis=1), axis=0)
    y = b.sub(b.mean(axis=1), axis=0)
    denom = np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))
    return ((x*y).sum(axis=1)/denom.where(eligible)).clip(-1,1)


def daily_stats(p, y, mask, dates):
    a, b = [pd.DataFrame(np.where(mask, z, np.nan), dtype=float) for z in (p,y)]
    daily = pd.DataFrame(dict(date=dates, n=mask.sum(1), IC=correlation(a,b),
                              RankIC=correlation(a.rank(axis=1),b.rank(axis=1))))
    stats = {}
    for key in ('IC','RankIC'):
        values = daily[key].dropna()
        sd = values.std(ddof=1)
        stats[key+'_days'] = len(values)
        stats[key] = values.mean()
        stats[key+'IR'] = values.mean()/sd if sd > 1e-12 else np.nan
    return stats, daily


def verify(run, data, cfg):
    if cfg['model'] != 'ST V3' or cfg['names'] not in [list(v3.NAMES), ['full',*SIMPLE]]:
        raise ValueError('非标准 ST V3 实验目录')
    if read(run/'test_complete.json') != dict(models=cfg['names'], seeds=cfg['seeds']):
        raise ValueError('TEST 完成记录不匹配')
    current = v3.v2.protocol(data, SimpleNamespace(**cfg))
    for path in (ROOT/'st_v3').glob('*.py'):
        current['software'][str(path.relative_to(ROOT))] = sha(path)
    for key, value in current.items():
        if json.loads(json.dumps(value)) != cfg[key]:
            raise ValueError(f'实验协议不一致，请使用原始数据和代码版本：{key}')
    frozen = read(run/'test_inputs.json')
    panel = data.panel
    digest = hashlib.sha256()
    for a in (data.x.numpy(), *(panel.arrays[k] for k in ('reference_dates','labels','label_valid_mask'))):
        digest.update(a[panel.indices['test']].tobytes())
    if digest.hexdigest() != frozen['sha']:
        raise ValueError('TEST 数据指纹不一致')
    records = {}
    for seed in cfg['seeds']:
        for name in cfg['names']:
            folder = run/f'seed{seed}'/name
            val = folder/'val.json'
            test = read(folder/'test.json')
            if sha(val) != frozen['validation'][str(val.relative_to(run))]:
                raise ValueError(f'VAL 文件变更：{val}')
            if test['model'] != name or test['seed'] != seed:
                raise ValueError(f'TEST 模型或种子不符：{folder}')
            if name not in SIMPLE:
                fingerprint = sha(folder/'best.pt')
                if fingerprint != test['checkpoint'] or fingerprint != read(val)['checkpoint']:
                    raise ValueError(f'检查点变更：{folder}')
            records[seed,name] = test
    return records


@torch.no_grad()
def predict(data, cfg, device, folder, name, seed):
    ids, y, _ = data.split('test',allow_test=True)
    w = cfg['window']
    seed_all(seed)
    if name == 'Zero':
        return np.zeros_like(y.numpy())
    if name == 'Median':
        return np.broadcast_to(data.median.numpy(),y.shape)
    if name == 'Ridge':
        return ridge(data,w)(ids)  # Original closed-form TRAIN-only fit, no stored weights.
    if name in DEEP:
        model = Control(name,data.shape,w)
    elif name == 'ST_V2':
        model = v3.STV2(data.shape)
    else:
        model = v3.STV3(data.shape,name)
    model.to(device)
    state = torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(state['model'])
    model.eval()
    scale = data.scale.to(device,dtype=torch.float32)
    return torch.cat([(model(x.to(device))*scale).cpu()
                      for x,_,_ in data.batches('test',w,cfg['batch'],allow_test=True)]).numpy()


def report(rows, out):
    frame = pd.DataFrame(rows)
    frame.to_csv(out/'metrics.csv',index=False)
    lines = ['TEST · MAE 商品等权，RMSE 和 DA 按有效样本合并，DA 单位 %，IR 未年化。',
             '最后一列为 Full 相对该行的 MAE 降幅。多种子按配对结果汇总为均值 ± 样本标准差。']
    summaries = []
    for h in (5,1,10,20):
        subset = frame[frame.horizon==h]
        for group in ('baseline','ablation'):
            lines += [f'\n## {h} 日 · {group}', '| 模型 | MAE | RMSE | DA% | IC | Rank IC | ICIR | Rank ICIR | Full 降幅 |',
                      '|---|'+'---:|'*len(METRICS)]
            for name, block in subset.groupby('model',sort=False):
                category = 'ablation' if name in v3.ABLATIONS else 'baseline'
                if name != 'full' and group != category:
                    continue
                cells = [v3.LABELS.get(name,name)]
                record = dict(horizon=h,group=group,model=name,seeds=len(block))
                for key in METRICS:
                    vals = block[key]
                    mean = vals.mean(skipna=False)
                    sd = vals.std(ddof=1,skipna=False)
                    record[key],record[key+'_sd'] = mean,sd
                    spec = '+.3f' if key=='Full_MAE_gain_pct' else '.3f' if key=='DA_pct' else '.9f' if key in ('MAE','RMSE') else '.6f'
                    cell = format(mean,spec)
                    if len(vals)>1:
                        cell += ' ± '+format(sd,spec.lstrip('+'))
                    cells.append(cell+('%' if key.endswith('_pct') else '') if np.isfinite(mean) else '—')
                lines.append('| '+' | '.join(cells)+' |')
                summaries.append(record)
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    text = '\n'.join(lines)+'\n'
    (out/'TEST.md').write_text(text,encoding='utf-8')
    print(text,flush=True)


def score(run, data, device, out):
    cfg = read(run/'protocol.json')
    records = verify(run,data,cfg)
    ids,y,mask = data.split('test',allow_test=True)
    dates = data.panel.arrays['reference_dates'][ids.numpy()]
    y, mask = y.numpy(), mask.numpy().astype(bool)
    out.mkdir(parents=True,exist_ok=False)
    rows, full = [], {}
    for i, ((seed,name), cached) in enumerate(records.items(),1):
        print(f'[{i}/{len(records)}] seed={seed} {name}',flush=True)
        pred = predict(data,cfg,device,run/f'seed{seed}'/name,name,seed)
        scores = population(pred,y,mask)
        horizons = [5] if name=='only5' else HORIZONS
        dest = out/f'seed{seed}'/name
        dest.mkdir(parents=True)
        predictions, daily = [], []
        for h in horizons:
            j = HORIZONS.index(h)
            actual = scores['horizons'][str(h)]
            mae = actual['commodity_macro_MAE']
            old = cached['horizons'][str(h)]
            if (abs(mae-old['commodity_macro_MAE']) > 1e-8 or
                    (h==5 and abs(mae-cached['primary']) > 1e-8) or
                    actual['valid_labels'] != old['valid_labels']):
                raise ValueError(f'{seed}/{name}/{h}d 原始 MAE 或有效样本不一致：{old} vs {actual}')
            if name=='full':
                full[seed,h] = mae
            a,b,m = pred[:,j],y[:,j],mask[:,j]
            extra, detail = daily_stats(a,b,m,dates)
            daily.append(detail.assign(horizon=h))
            t,c = np.nonzero(m)
            predictions.append(pd.DataFrame(dict(date=dates[t],target=np.asarray(data.panel.targets)[c],
                                                  horizon=h,prediction=a[t,c].astype(float),actual=b[t,c])))
            row = dict(seed=seed,model=name,horizon=h,MAE=mae,RMSE=actual['RMSE'],
                       DA_pct=100*actual['Hit'],valid_labels=int(m.sum()),**extra,
                       Full_MAE_gain_pct=v3.percentage(mae,full[seed,h]))
            rows.append(row)
            if h==5:
                print(f"  MAE5={mae:.9f} DA={row['DA_pct']:.3f}% IC={row['IC']:.6f} RankIC={row['RankIC']:.6f} Full降幅={row['Full_MAE_gain_pct']:+.3f}%",flush=True)
        pd.concat(predictions).to_csv(dest/'predictions.csv.gz',index=False)
        pd.concat(daily).to_csv(dest/'daily.csv',index=False)
    report(rows,out)
    save(out/'complete.json',dict(run=str(run),protocol_sha=sha(run/'protocol.json'),
         script_sha=sha(Path(__file__)),device=str(device),rows=len(rows),seeds=cfg['seeds']))
    print('评价完成',out,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,help='已完成 TEST 的 V3 实验目录')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'datasets/us_market_v1/processed/v1')
    parser.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(),4))
    data = Data(args.data_dir)
    run = args.run
    if not run:
        audit = data.panel.training_audit()
        candidates = [p.parent for p in sorted((ROOT/'runs/st_v3').glob('*_suite_n*/test_complete.json'))
                      if read(p.parent/'protocol.json')['data']==audit]
        if len(candidates)!=1:
            raise SystemExit(f'找到 {len(candidates)} 个匹配的完整实验，请用 --run 指定目录。候选：{candidates}')
        run = candidates[0]
    out = ROOT/'runs/st_v3_metrics'/run.name/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    print('实验',run,'设备',args.device,'输出',out,flush=True)
    score(run,data,args.device,out)


if __name__=='__main__':
    main()
