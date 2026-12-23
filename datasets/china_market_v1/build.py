"""Build China V1 offline from a frozen repair snapshot and exchange contract caches."""
import argparse
import csv
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from panel_cn import BASE, DEFAULT, NAMES, ChinaData
from cmgm_c4.common import save, read, sha
from cmgm_c4.data.panel import MarketPanel
from _triweave_features import (KINDS, HORIZONS, TrainScaler, registry, feature_panel,
                                 transform, chained_index, complete_window)
from audit import read as table, numeric, rebuild, check_chain, as_float
from fetch import VENUES, BONDS, spreads
from st_v2.data import curve, standardize

SOURCE = BASE/'runs/2007-01-31/snapshot_2026-12-20_repair'
BOND_IDS = [n for n in BONDS if not n.startswith(('CORP_', 'CREDIT_'))]
PRODUCTS = [s for v, group in VENUES.items() if v!='DCE' for s in group.split()]
FIELDS = ('value','volume','amount','turnover','open_interest','high','low','range_close')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def labels(returns, split):
    """Complete 60-return history through t, then compound strictly t+1..t+h."""
    y = np.zeros((*returns.shape,len(HORIZONS)),np.float32)
    mask = np.zeros_like(y,bool)
    history = complete_window(np.isfinite(returns),60)
    for j,h in enumerate(HORIZONS):
        forward = np.lib.stride_tricks.sliding_window_view(returns[1:],h,axis=0)
        ok = history[:-h] & np.isfinite(forward).all(-1)
        ok &= ((split[:-h]==split[h:]) & (split[:-h]!='WARMUP'))[:,None]
        y[:-h,:,j] = np.where(ok,(1+forward).prod(-1)-1,0)
        mask[:-h,:,j] = ok
    return y,mask


def membership(snapshot, calendar, days):
    m = pd.read_csv(snapshot/'members.csv',usecols=['date','code'])
    require(not m.isna().any().any() and not m.duplicated().any()
            and m.code.str.fullmatch(r'(sh|sz)\.\d{6}').all() and m.date.isin(calendar).all(),
            '成分股主键异常')
    counts = m.groupby('date').size().reindex(days)
    require(counts.between(480,520).all(),'成分股日历缺失或数量异常')
    # File names use the full membership history, not just the training interval.
    return {sym:pd.Index(g.date.sort_values()) for sym,g in m.groupby('code')
            if g.date.isin(days).any()}


def stock(raw, sym, dates, days):
    path = raw/'stock'/f'{sym}_{dates[0]}_{dates[-1]}.csv'
    df = table(path)
    require(df.code.eq(sym).all() and numeric(df.adjustflag).eq(1).all(),f'股票代码或复权方式异常 {sym}')
    df = df.reindex(days)
    active = days.isin(dates) & numeric(df.tradestatus).eq(1) & numeric(df.close).gt(0)
    frame = pd.DataFrame(index=days)
    for dest,src in [('value','close'),('volume','volume'),('amount','amount'),('turnover','turn')]:
        z = numeric(df[src])
        frame[dest] = z.where(active & (z>0 if dest=='volume' else z>=0))
    return frame


def bond_frames(snapshot, days):
    full = table(snapshot/'bonds.csv')[BOND_IDS].apply(numeric)
    # Conservative release lag: at t only use the preceding reference session.
    df = full.reindex(days).shift(1)
    check = spreads(df.copy())
    for key in BOND_IDS:
        if key.startswith('TERM_'):
            require(np.allclose(check[key],df[key],equal_nan=True,rtol=0,atol=1e-6),f'利差错误 {key}')
            df[key] /= 100  # bps to percentage points
        if key.startswith('WEALTH_'):
            df[key] = df[key].where(df[key]>0)
        require(df[key].notna().any(),f'债券节点全空 {key}')
    return {key:df[[key]].rename(columns={key:'value'}) for key in BOND_IDS}


def contract_frames(snapshot, raw, calendar, days):
    frames = {}
    for venue,group in VENUES.items():
        if venue=='DCE':
            continue
        print('复核逐合约结算价、持仓及换月',venue)
        ref = rebuild(raw,venue,calendar)
        selected = {}
        for sym in group.split():
            d = table(snapshot/'continuous'/f'{sym}.csv')
            r = ref.loc[ref['product'].eq(sym)].drop(columns='product').set_index('date')
            require(d.index.equals(r.index) and not check_chain(d,r).any(),f'{sym} 换月复算失败')
            d = d.reindex(days)
            ret = numeric(d.daily_return)
            require(ret.dropna().gt(-1).all(),f'{sym} 收益率异常')
            level,segment = chained_index(ret.values,numeric(d.segment).ge(0).to_numpy())
            frame = pd.DataFrame(dict(value=level,segment=segment,ret=ret,contract=d.contract,
                                      settle=d.settle,roll=d['roll']),index=days)
            frames[sym] = frame
            selected[sym] = d.contract.where(ret.notna()).to_numpy()
        details = {s:[] for s in selected}
        for i,day in enumerate(days):
            path = raw/'contracts'/venue/(day+'.csv')
            if not path.exists():
                continue
            books = {s:{} for s in selected}
            with path.open(encoding='utf-8-sig',newline='') as fp:
                for row in csv.DictReader(fp):
                    books[row['product']][int(row['delivery'])] = row
            for sym,book in books.items():
                key = selected[sym][i]
                if not np.isfinite(key):
                    continue
                row = book[key]
                far = [k for k,r in book.items() if k>key and as_float(r['settle'])>0
                       and as_float(r['open_interest'])>0]
                later = max(far,key=lambda k:(as_float(book[k]['open_interest']),-k)) if far else None
                high,low,close = (as_float(row.get(col)) for col in ['high','low','close'])
                if not (high>=close>=low>0):
                    high=low=close=np.nan
                details[sym].append((day,as_float(row.get('volume')),as_float(row['open_interest']),
                                     high,low,close,later,as_float(book[later]['settle']) if later else np.nan))
        for sym,records in details.items():
            marks = pd.DataFrame(records,columns=['date','volume','open_interest','high','low','range_close',
                                                   'FORWARD_CONTRACT','FORWARD']).set_index('date')
            frame = frames[sym].join(marks)
            x = frame.assign(PRICE=frame.settle,PRICE_CONTRACT=frame.contract,CARRY=np.nan,CARRY_CONTRACT=np.nan)
            frame[['curve_spread','annualized_basis']] = curve(x)
            frames[sym] = frame
    return frames


def feature_block(assets, frames, days):
    shape = len(days),len(assets)
    aligned = {col:np.column_stack([d[col].to_numpy(dtype=float) if col in d else np.full(len(days),np.nan)
                                    for d in frames]) for col in FIELDS}
    q = np.isfinite(aligned['value'])
    obs = np.broadcast_to(days.to_numpy(dtype='datetime64[D]')[:,None],shape).copy()
    spreads_map = {}
    if assets[0]['market']=='bond':
        obs[1:] = obs[:-1].copy()
        spreads_map = {f'term_10Y_{t}_bps':('GOV_10Y','GOV_'+t) for t in ['1Y','3Y']}
    age = (days.to_numpy(dtype='datetime64[D]')[:,None]-obs).astype(float)
    aligned.update(valid=q,age_days=age,observation_day=obs,
                   price_segment=np.column_stack([d.segment if 'segment' in d else np.zeros(len(days))
                                                  for d in frames]))
    x,m,app = feature_panel(aligned,assets,spreads_map)
    m &= q[:,:,None]
    if assets[0]['market']=='stock':
        x[:,:,11][m[:,:,11]] = np.log1p(x[:,:,11][m[:,:,11]])
    if assets[0]['market']=='commodity':
        roll = np.column_stack([d['roll'].eq(1) for d in frames])
        for ch in [11,14]:
            m[:,:,ch] &= ~roll
    return x,m,app,q


def blocks(assets):
    for market in ['stock','bond','commodity']:
        indices = [i for i,a in enumerate(assets) if a['market']==market]
        for i in range(0,len(indices),48):
            yield slice(indices[i],min(indices[i]+48,indices[-1]+1))


def features(out, assets, days, split, get_frame):
    shape = (len(days),len(assets),28)
    def mmap(name,dtype):
        return np.lib.format.open_memmap(out/(name+'.npy'),mode='w+',dtype=dtype,shape=shape)
    x,m = mmap('features',np.float32),mmap('feature_valid_mask',bool)
    q,app = np.zeros(shape[:2],bool),np.zeros(shape[1:],bool)
    train = split=='TRAIN'
    scaler = TrainScaler(1e-8,30)
    for sl in blocks(assets):
        part = assets[sl]
        frames = [get_frame(a) for a in part]
        values,valid,applies,quotes = feature_block(part,frames,days)
        values = values.astype(np.float32)
        x[:,sl,:26],m[:,sl,:26],app[sl,:26],q[:,sl] = values,valid,applies,quotes
        for kind in KINDS:
            idx = [i for i,a in enumerate(part) if a['economic_type']==kind]
            if idx:
                scaler.add(kind,values[train][:,idx].astype(float),valid[train][:,idx])
        if part[0]['market']=='commodity':
            curves = np.stack([f[NAMES[-2:]].values for f in frames],1)
            fit = curves[train]
            z,ok = standardize(curves,train)
            x[:,sl,26:],m[:,sl,26:],app[sl,26:] = z,ok,True
            save(out/'curve_scaler.json',dict(mean=np.nanmean(fit,(0,1)).tolist(),
                                              std=np.nanstd(fit,(0,1)).tolist(),clip=6))
        if sl.start%240==0:
            print('生成特征',sl.stop,'/',len(assets))
    params = scaler.params()
    save(out/'scaler.json',params)
    for sl in blocks(assets):
        part = assets[sl]
        z,ok = transform(x[:,sl,:26].astype(float),m[:,sl,:26],part,params)
        x[:,sl,:26],m[:,sl,:26] = z,ok
        for p in params:
            if p['insufficient_train_support']:
                for j,a in enumerate(part,sl.start):
                    if a['economic_type']==p['economic_type']:
                        app[j,p['feature_index']] = False
    x.flush()
    m.flush()
    np.save(out/'feature_applicable_mask.npy',app)
    np.save(out/'input_valid_mask.npy',q)
    return shape


def build(snapshot,out):
    raw = snapshot.parent/'raw'
    calendar = table(snapshot/'calendar.csv').index
    days = calendar[calendar>='2014-01-01']
    split = np.select([days<'2015-01-01',days<'2023-01-01',days<'2025-01-01'],
                      ['WARMUP','TRAIN','VAL'],default='TEST')
    require((split=='WARMUP').sum()>=80 and days[-1]>='2026-12-18','日历不完整')
    members = membership(snapshot,calendar,days)
    bonds = bond_frames(snapshot,days)
    futures = contract_frames(snapshot,raw,calendar,days)
    assets = [dict(asset_id=s,market='stock',economic_type=KINDS[0]) for s in members]
    assets += [dict(asset_id=s,market='bond',economic_type=KINDS[2 if s.startswith('WEALTH_') else 1])
               for s in bonds]
    assets += [dict(asset_id='FUT_'+s,market='commodity',economic_type=KINDS[3]) for s in PRODUCTS]
    print('历史股票ID',len(members),'债券',len(bonds),'期货',len(PRODUCTS))
    def get_frame(a):
        key = a['asset_id']
        if a['market']=='stock':
            return stock(raw,key,members[key],days)
        return bonds[key] if key in bonds else futures[key[4:]]
    shape = features(out,assets,days,split,get_frame)
    daily = np.column_stack([futures[s].ret for s in PRODUCTS])
    y,m = labels(daily,split)
    report = pd.DataFrame({'product':PRODUCTS})
    for part in ('TRAIN','VAL','TEST'):
        rows = split==part
        report[part+'_labels5'] = m[rows,:,1].sum(0)
        report[part+'_returns'] = np.isfinite(daily[rows]).sum(0)
    report.to_csv(out/'samples.csv',index=False)
    for name,v in dict(reference_dates=np.asarray(days.tolist(),dtype='U10'),split=split,
                       daily_returns=daily,labels=y,label_valid_mask=m).items():
        np.save(out/(name+'.npy'),v)
    reg = registry()
    reg[11]['transformation'] = 'stock log volume ratio, futures relative change except rolls'
    reg[14]['transformation'] += ', exclude rolls'
    for k in (23,24):
        reg[k]['source_field'] = reg[k]['source_field'].replace('CN_GOV','GOV')
    reg[16]['transformation'] = 'observed quotes only, absent tokens masked'
    for i in (0,1,2,3,4,5,6,7,8,9,10):
        reg[i]['source_field'] = 'stock adjusted close, wealth index or segmented settlement index'
    for k,name in enumerate(NAMES[-2:],26):
        reg.append(dict(index=k,feature_name=name,source_field='selected and later contract settlements'))
    save(out/'feature_registry.json',reg)
    save(out/'asset_manifest.json',assets)
    save(out/'target_manifest.json',dict(target_ids=['FUT_'+s for s in PRODUCTS],
         horizons=list(HORIZONS),label_type='decimal_return',primary=5,history=60))
    save(out/'coverage.json',dict(protocol='CHINA_MARKET_V1',full_target_coverage=True,
         feature_shape=list(shape),st_shape=dict(nodes=len(assets),stocks=len(members),
         bonds=len(bonds),targets=len(PRODUCTS),features=28),snapshot=snapshot.name,bond_lag=1))
    save(out/'checksums.json',{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})


def verify(out):
    for name,digest in read(out/'checksums.json').items():
        require(sha(out/name)==digest,f'文件校验不符 {name}')
    panel = MarketPanel(out)
    a = panel.arrays
    require(panel.targets==['FUT_'+s for s in PRODUCTS] and panel.shape['bonds']==len(BOND_IDS),
            '市场或目标清单不符')
    ret = np.load(out/'daily_returns.npy',allow_pickle=False)
    for sl in blocks(read(out/'asset_manifest.json')):
        x,m = a['features'][:,sl],a['feature_valid_mask'][:,sl]
        require(np.isfinite(x).all() and not np.any(x[~m]),'无效特征未清零')
        require(not (m & ~a['feature_applicable_mask'][sl]).any()
                and not (m.any(-1) & ~a['input_valid_mask'][:,sl]).any(),'掩码错误')
    y,m = labels(ret,a['split'])
    require(np.array_equal(m,a['label_valid_mask']) and np.array_equal(y,a['labels']),'标签复核失败')
    for name in ('train','val','test'):
        ds = panel.dataset(name,allow_test=True)
        ids = ds.origins
        valid = m[ids,:,1]
        print(name,'5日有效日期',int(valid.any(1).sum()),'标签',int(valid.sum()),
              '各品种最少',int(valid.sum(0).min()))
        require(np.all(a['split'][ids[valid.any(1)]+5]==name.upper()),'5日标签越界')
        product = np.ones_like(y[ids,:,1],dtype=float)
        for step in range(1,6):
            rows = valid.any(1)
            product[rows] *= 1 + ret[ids[rows]+step]
        require(np.allclose((product-1)[valid],y[ids,:,1][valid],atol=1e-7,rtol=1e-6),
                '5日收益逐日复合验算错误')
    data = ChinaData(out)
    x,_,valid = next(data.batches('train',60,1))
    require(x.shape==(1,60,len(read(out/'asset_manifest.json')),56) and valid[:,1].any(),
            'V4 批次异常')
    print('China V1 验收通过',data.shape,'预测目标',panel.targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.verify or out.exists():
        require((out/'checksums.json').is_file(),'缺少完整面板，请检查路径或指定新的 --output')
        print('只校验已有面板',out)
        verify(out)
        return
    snapshot = args.snapshot.resolve()
    require((snapshot/'calendar.csv').is_file(),f'找不到补采快照 {snapshot}')
    days = table(snapshot/'calendar.csv').index.to_numpy(dtype='datetime64[D]')
    require(len(days)>1 and np.diff(days).max()<=np.timedelta64(16,'D'),
            '参考交易日历存在超过16天的断档，请复核')
    out.parent.mkdir(parents=True,exist_ok=True)
    with (snapshot.parent/'.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with TemporaryDirectory(dir=out.parent,prefix='.cn-') as tmp:
            build(snapshot,Path(tmp))
            verify(Path(tmp))
            Path(tmp).rename(out)
    print('已保存',out)


if __name__=='__main__':
    main()
