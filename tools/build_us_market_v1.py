"""Rebuild the US V1 panel from pinned historical membership, FRED and the original raw archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

import prepare_portbench_pysystemtrade as pb
from _triweave_features import KINDS, HORIZONS, TrainScaler, feature_panel, transform, registry

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'datasets/us_market_v1'
RAW = BASE/'raw'
PANEL = BASE/'processed/v1'
sys.path[:0] = [str(ROOT/'src'), str(ROOT), str(BASE/'.deps')]
from cmgm_c4.common import sha, read, save
from cmgm_c4.data.panel import MarketPanel

PROTOCOL = 'US_MARKET_V1'
EXTRA = ('DGS3','DGS7','DGS20','DFII7','DFII20','DAAA','DBAA')
CREDIT = ('BAMLC0A0CM','BAMLC0A4CBBB','BAMLH0A0HYM2')
TERM = ('T10Y2Y','T10Y3M','T10YIE','T5YIE','T5YIFR')
ETFS = 'HYG IEF JNK LQD SCHP SHV SHY STIP TIP TLH TLT VCIT'.split()
FILES = read(BASE/'sources.json')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fred_data(path):
    table = pd.read_csv(path,dtype=str).fillna('')
    return table[table.observation_date.between('2014-12-20',pb.END)]


def verify_source(path,item):
    if 'period_sha256' in item:
        content = fred_data(path).to_csv(index=False,lineterminator='\n').encode()
        return hashlib.sha256(content).hexdigest()==item['period_sha256']
    return path.stat().st_size==item['size'] and sha(path)==item['sha256']


def fetch(name):
    item = FILES[name]
    path = RAW/('sp500_verified.parquet' if name=='prices.parquet' else name)
    if path.exists() and verify_source(path,item):
        return
    if name == 'prices.parquet':
        # GitHub release data can time out in one transfer. Validate final bytes before use.
        block = 5000000
        def get(i):
            chunk = RAW/f'chunk{i:02}'
            start = i*block
            stop = min(item['size'],start+block)
            if not chunk.exists() or chunk.stat().st_size!=stop-start:
                subprocess.run(['curl','-fsSL','--retry','4','--connect-timeout','45','--max-time','600',
                                '-r',f'{start}-{stop-1}','--max-filesize',str(stop-start),
                                '-o',str(chunk),item['url']],check=True)
                check(chunk.stat().st_size==stop-start,f'Incomplete range {i}')
            return chunk
        with ThreadPoolExecutor(5) as pool:
            pieces = list(pool.map(get, range((item['size']+block-1)//block)))
        tmp = RAW/'assembled.parquet'
        with tmp.open('wb') as stream:
            for chunk in pieces:
                with chunk.open('rb') as f:
                    shutil.copyfileobj(f,stream)
    else:
        tmp = RAW/(name+'.part')
        subprocess.run(['curl','-fsSL','--retry','4','--max-time','180','-o',str(tmp),item['url']],check=True)
    check(verify_source(tmp,item),f'Source differs from pinned hash: {name}')
    if path.exists():
        raise FileExistsError(f'Inspect existing mismatched file before replacing: {path}')
    tmp.rename(path)


def check_local(folder, manifest, needed):
    entries = {r['path']:r for r in read(manifest)['files']}
    for path in needed:
        check(sha(folder/path)==entries[path]['sha256'],f'Unexpected raw data: {path}')


def stocks(dates):
    import duckdb
    db = duckdb.connect(config={'threads': 3})
    db.execute('SET autoinstall_known_extensions=false')
    spans = db.execute('SELECT * FROM read_parquet(?)', [str(RAW/'membership_intervals.parquet')]).df()
    spans = spans[(spans.start <= dates[-1]) & (spans.end.isna() | (spans.end>dates[0]))]
    names = sorted(spans.ticker.unique().tolist())
    member = pd.DataFrame(False,index=dates,columns=names)
    for name,start,end in spans[['ticker','start','end']].itertuples(index=False):
        member.loc[(dates>=start) & ((dates<end) | pd.isna(end)),name] = True
    check(member.sum(axis=1).between(490,515).all(),'Unexpected membership counts')
    snapshots = db.execute('SELECT date,ticker FROM read_parquet(?) WHERE date BETWEEN ? AND ?',
                           [str(RAW/'members.parquet'),pb.START,pb.END]).df()
    checked = 0
    for date, group in snapshots.groupby('date'):
        if date in dates:
            check(set(group.ticker)==set(member.columns[member.loc[date]]), f'Index snapshot mismatch {date}')
            checked += 1
    check(checked>0,'Missing index snapshots')
    df = db.execute("""SELECT date,ticker,adj_close,volume,source FROM read_parquet(?)
                       WHERE date BETWEEN ? AND ?""",[str(RAW/'sp500_verified.parquet'),pb.START,pb.END]).df()
    db.close()
    df = df[df.ticker.isin(names)]
    check(not df.duplicated(['date','ticker']).any(),'Duplicate security/date')
    excluded = set(pd.read_csv(RAW/'recycled_tickers.csv').ticker)
    check(not excluded.intersection(names),'Ticker reuse must be resolved')
    quotes = df[~df.source.fillna('').str.contains('carried',case=False)]
    def wide(col):
        return quotes.pivot(index='date',columns='ticker',values=col).reindex(index=dates,columns=names).where(member)
    price = wide('adj_close')
    volume = wide('volume')
    price = price.where((price>0)&np.isfinite(price)&(volume.isna()|(volume>0)))
    volume = volume.where((volume>=0)&np.isfinite(volume)&price.notna())
    check((price.notna().sum(1)>=.98*member.sum(1)).all(),'Too many missing stock quotes')
    check((price.notna().sum()>0).all(),'Stocks with no available observations')
    rows = []
    for name in names:
        info = pb.node('EQ_'+name,KINDS[0],'sp500_verified.parquet',symbol=name,
                       first_member=str(member.index[member[name]][0].date()),
                       active_sessions=int(member[name].sum()),observed_sessions=int(price[name].count()))
        rows.append((info,pd.DataFrame(dict(value=price[name],volume=volume[name],
                       observed=dates.where(price[name].notna())),index=dates)))
    return rows,member.to_numpy(),checked


def bonds(folder,dates,train):
    origin = folder/'raw_data'
    rows = []
    for ticker in ETFS:
        path = origin/'yahoo/bonds'/f'{ticker}.csv'
        aligned = pb.observed_prices(pd.read_csv(path),dates,'date','close','volume')
        rows.append((pb.node('ETF_'+ticker,KINDS[2],str(path.relative_to(folder)),symbol=ticker),
                     aligned.assign(observed=dates.where(aligned.value.notna()))))
    for code in (*pb.RATES,*EXTRA,*CREDIT,*TERM):
        if code in EXTRA:
            source = code+'.csv'
            data = fred_data(RAW/source).rename(columns={'observation_date':'date',code:'value'})
        else:
            source = f'raw_data/fred/bonds/{code}.csv'
            data = pd.read_csv(folder/source)
        data.date = pd.to_datetime(data.date)
        data.value = pd.to_numeric(data.value,errors='coerce')
        data = data[np.isfinite(data.value)].sort_values('date')
        check(data.date.is_unique,'Duplicate FRED day '+code)
        pos = data.date.searchsorted(dates,side='left')-1
        obs = data.iloc[np.maximum(pos,0)].set_index(dates)
        age = (dates-pd.DatetimeIndex(obs.date)).days.to_numpy()
        valid = (pos>=0)&(age>0)&(age<=5)
        group = ('credit_spread' if code in CREDIT else 'term_or_inflation' if code in TERM
                 else 'corporate_yield' if code in ('DAAA','DBAA') else 'treasury_yield')
        info = pb.node('RATE_'+code,KINDS[1],source,unit='percent',series=group)
        rows.append((info,pd.DataFrame(dict(value=obs.value.where(valid),observed=obs.date.where(valid)))))
    for meta,frame in rows:
        check(frame.value[train].count()>=60,'Insufficient history '+meta['asset_id'])
    return rows


def prepare_local(dates,train,split):
    old = pb.DATA
    folder = old/'raw/portbench'
    needed = [f'raw_data/yahoo/bonds/{s}.csv' for s in ETFS]
    needed += [f'raw_data/yahoo/equities/{s}.csv' for s in ('QQQ','VTI','IWM')]
    needed += [f'raw_data/fred/bonds/{s}.csv' for s in (*pb.RATES,*CREDIT,*TERM)]
    check_local(folder,old/'PORTBENCH_DOWNLOAD.json',needed)
    fixed = bonds(folder,dates,train)
    original = read(old/'processed/v1/target_manifest.json')['targets']
    selected = [a['symbol'] for a in original if a['region']=='US' and a['currency']=='USD']
    check(len(selected)==32 and 'CANOLA' not in selected,'Unexpected PST universe')
    pst = old/'raw/pysystemtrade'
    manifest = old/'PYSYSTEMTRADE_DOWNLOAD.json'
    needed = [f'data/futures/multiple_prices_csv/{s}.csv' for s in selected]
    check_local(pst,manifest,needed)
    subset = read(manifest)
    subset['files'] = [r for r in subset['files'] if r['path'] in needed]
    save(BASE/'PYSYSTEMTRADE_DOWNLOAD.json',subset)
    for file in needed:
        target = RAW/'pysystemtrade'/file
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            shutil.copyfile(pst/file,target)
        check(sha(target)==sha(pst/file),f'Changed input: {file}')
    inventory = read(old/'DOWNLOAD_COVERAGE.json')['pysystemtrade']['multiple_price_instruments']
    futures,marks,rolls,excluded = pb.future_sources(RAW/'pysystemtrade/data/futures',dates,split,
                                                    {s:inventory[s] for s in selected})
    check(not excluded and len(futures)==32,'Lost a commodity')
    return fixed,futures,marks,rolls


def us_features(aligned,assets,spreads):
    values,masks,applicable = feature_panel(aligned,assets,spreads)
    # Positive adjacent stock volumes only. Log-ratios avoid the unbounded
    # leverage of an extremely small trading-volume denominator.
    ch = 11
    check(registry()[ch]['feature_name']=='volume_change_1d','Feature registry changed')
    for j,asset in enumerate(assets):
        if asset['market']=='stock':
            keep = masks[:,j,ch]
            values[keep,j,ch] = np.log1p(values[keep,j,ch])
    return values,masks,applicable


def make_features(rows, dates, train):
    assets = [asset for asset, _ in rows]
    values = [frame for _, frame in rows]
    value = np.column_stack([frame.value for frame in values])
    obs = np.column_stack([frame.observed.to_numpy(dtype="datetime64[D]") for frame in values])
    ages = (dates.to_numpy(dtype="datetime64[D]")[:, None] - obs).astype("timedelta64[D]")
    q = np.isfinite(value) & ~np.isnat(obs)
    observed_age = ages.astype(np.float64)
    aligned = dict(value=value, valid=q, quote_valid=q, observation_day=obs,
                   age_days=np.where(q, observed_age, np.nan))
    for name in ("volume", "amount", "turnover", "open_interest", "high", "low"):
        aligned[name] = np.column_stack([frame[name] if name in frame else np.full(len(dates), np.nan)
                                         for frame in values])
    aligned["price_segment"] = np.column_stack([frame.segment if "segment" in frame else np.zeros(len(dates), np.int32)
                                                 for frame in values])
    spreads = {"term_10Y_1Y_bps": ("RATE_DGS10", "RATE_DGS1"),
               "term_10Y_3Y_bps": ("RATE_DGS10", "RATE_DGS3")}
    x, valid, applicable = us_features(aligned, assets, spreads)
    # Keep prospective entrants usable via TRAIN-pooled parameters. Only
    # structurally applicable channels with sufficient TRAIN support are retained.
    valid &= q[...,None]
    scaler = TrainScaler(epsilon=1e-8, minimum_count=30)
    for kind in KINDS:
        indices = [i for i, a in enumerate(assets) if a["economic_type"] == kind]
        scaler.add(kind, x[train][:, indices], valid[train][:, indices])
    params = scaler.params()
    for p in params:
        if p['insufficient_train_support']:
            for i,a in enumerate(assets):
                if a['economic_type']==p['economic_type']:
                    applicable[i,p['feature_index']] = False
    features, mask = transform(x, valid, assets, params)
    end = np.flatnonzero(train)[-1] + 1
    prefix_x, prefix_valid, _ = us_features({k: v[:end] for k, v in aligned.items()}, assets, spreads)
    np.testing.assert_array_equal(prefix_x, x[:end])
    prefix_valid &= q[:end,...,None]
    np.testing.assert_array_equal(prefix_valid, valid[:end])
    prefix_scaled, prefix_scaled_mask = transform(prefix_x, prefix_valid, assets, params)
    np.testing.assert_array_equal(prefix_scaled, features[:end])
    np.testing.assert_array_equal(prefix_scaled_mask, mask[:end])
    assert np.isfinite(features).all() and not np.any(features[~mask])
    assert (observed_age[q] >= 0).all()
    return assets, features, mask, applicable, q, obs, params


def build():
    check(not PANEL.exists(),f'Output exists: {PANEL}')
    dates = pb.calendar(pb.DATA/'raw/portbench')
    day = dates.to_numpy(dtype='datetime64[D]').astype('U10')
    split = np.select([day<pb.TRAIN_START, day<=pb.TRAIN_END, day<=pb.VAL_END],
                      ['WARMUP','TRAIN','VAL'], default='TEST')
    train = split=='TRAIN'
    stock,member,checked = stocks(dates)
    print(f'S&P 500: {len(stock)} historical symbols, {checked} snapshots',flush=True)
    fixed,futures,marks,rolls = prepare_local(dates,train,split)
    print(f'{len(fixed)} bond and rate nodes, {len(futures)} futures',flush=True)
    rows = stock+fixed+futures
    assets,x,fm,app,q,obs,params = make_features(rows,dates,train)
    n = len(stock)
    check(not (q[:,:n]&~member).any(),'Out-of-universe equity quote')
    check(not (fm & ~app).any(),'Inapplicable channel')
    check(not fm[~q].any(),'Unavailable nodes must be completely masked')
    rate = np.array([a['economic_type']==KINDS[1] for a in assets])
    lag = (dates.to_numpy(dtype='datetime64[D]')[:,None]-obs[:,rate]).astype(int)[q[:,rate]]
    check(lag.min()>=1 and lag.max()<=5,'FRED timing')
    targets = [a for a,_ in futures]
    ids = [a['asset_id'] for a in targets]
    levels = np.column_stack([f.value for _,f in futures])
    daily = np.column_stack([f.daily_return for _,f in futures])
    segments = np.column_stack([f.segment for _,f in futures])
    labels,mask = pb.make_labels(levels,segments,split)
    for k,h in enumerate(HORIZONS):
        returns = np.prod(1+np.lib.stride_tricks.sliding_window_view(daily[1:],h,axis=0),axis=-1)-1
        ok = np.isfinite(returns)&(split[:-h,None]==split[h:,None])&(split[:-h,None]!='WARMUP')
        np.testing.assert_array_equal(ok,mask[:-h,:,k])
        np.testing.assert_allclose(labels[:-h,:,k][ok],returns[ok],rtol=1e-10,atol=1e-12)
    ref = pb.DATA/'processed/v1'
    columns = [read(ref/'target_manifest.json')['target_ids'].index(code) for code in ids]
    np.testing.assert_array_equal(day,np.load(ref/'reference_dates.npy'))
    np.testing.assert_array_equal(split,np.load(ref/'split.npy'))
    np.testing.assert_array_equal(mask,np.load(ref/'label_valid_mask.npy')[:,columns])
    np.testing.assert_allclose(labels,np.load(ref/'labels.npy')[:,columns],rtol=0,atol=1e-12)
    shape = dict(nodes=len(assets),stocks=n,bonds=len(fixed),targets=len(ids),features=x.shape[2])
    splits = {}
    for name in ('TRAIN','VAL','TEST'):
        use = split==name
        counts = mask[use].sum(0)
        check(counts.min()>0,name+' missing labels')
        splits[name] = dict(start=str(day[use][0]),end=str(day[use][-1]),sessions=int(use.sum()),
            origins=int(mask[use].any(axis=(1,2)).sum()),valid_labels=dict(zip(HORIZONS,counts.sum(0).tolist())),
            stock_member_quote_fraction=float(q[use,:n].sum()/member[use].sum()),
            bond_quote_fraction=float(q[use,n:n+len(fixed)].mean()),
            futures_quote_fraction=float(q[use,-len(ids):].mean()),
            by_target={s:dict(zip(HORIZONS,row.tolist())) for s,row in zip(ids,counts)})
    PANEL.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=PANEL.parent) as temp:
        out = Path(temp)/'panel'
        out.mkdir()
        for key,array in dict(features=x,feature_valid_mask=fm,feature_applicable_mask=app,
                input_valid_mask=q,observation_day=obs,stock_membership=member,reference_dates=day,
                split=split,labels=labels,label_valid_mask=mask,futures_daily_return=daily,
                futures_index=levels,futures_segment=segments).items():
            np.save(out/(key+'.npy'),array,allow_pickle=False)
        (out/'futures_marks').mkdir()
        for code,table in marks.items():
            table.to_csv(out/'futures_marks'/f'{code}.csv',index_label='reference_date')
        reg = registry()
        for r in reg:
            r['source_field'] = r['source_field'].replace('CN_GOV_YIELD_10Y','RATE_DGS10')
        reg[11].update(transformation='Stocks: log(volume[t]/volume[t-1]), both positive and members',
                       output_unit='log ratio (stocks)')
        reg[16]['availability_rule'] = 'Masked for unavailable nodes, including non-members'
        reg[16]['transformation'] = '1 when observed, otherwise masked'
        save(out/'feature_registry.json',reg)
        save(out/'scaler_params.json',params)
        save(out/'asset_manifest.json',assets)
        save(out/'target_manifest.json',dict(target_ids=ids,horizons=list(HORIZONS),label_type='decimal_return',targets=targets))
        save(out/'roll_events.json',rolls)
        save(out/'coverage.json',dict(st_shape=shape,feature_shape=list(x.shape),protocol_id=PROTOCOL,
             splits=splits,full_target_coverage=True,target_families=dict(pb.Counter(a['family'] for a in targets))))
        save(out/'protocol.json',dict(protocol_id=PROTOCOL,reference='QQQ verified with IWM/VTI',
             cutoff='D+1 08:00 America/New_York (archive convention, not execution)',
             stocks='membership [start,end), adj_close, exclude carried-tag and zero volume, no nonmember history',
             rates='strictly previous available FRED observation, age 1 to 5 calendar days',
             futures='PST US region and USD in original 43 targets. Same-timestamp roll and segment masks.',
             normalized='TRAIN only, pooled by economic type. Two curve channels added by V3 loader.',
             sources=FILES,original_sources=read(ref/'protocol.json')['source_revisions'],
             code_sha256={f.name:sha(f) for f in [Path(__file__),Path(pb.__file__),Path(__file__).with_name('_triweave_features.py')]}))
        panel = MarketPanel(out)
        for name,summary in splits.items():
            ds=panel.dataset(name.lower(),allow_test=name=='TEST')
            check(len(ds)==summary['origins'] and ds.origins.min()>=59,'Origin mismatch')
        audit = dict(status='PASS',shape=shape,stock_members_min=int(member.sum(1).min()),
                     stock_members_max=int(member.sum(1).max()),missing_member_quotes=int(member.sum()-q[:,:n].sum()),
                     stock_snapshots_verified=checked,roll_events=len(rolls),
                     valid_roll_events=sum(r['return_1'] is not None for r in rolls),
                     training_audit=panel.training_audit(),
                     same_labels_as_original_32=True,train_prefix_equal=True,member_mask_checked=True,
                     files={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file()})
        save(out/'AUDIT.json',audit)
        out.rename(PANEL)


def verify():
    audit=read(PANEL/'AUDIT.json')
    for name,digest in audit['files'].items():
        check(sha(PANEL/name)==digest,'Mismatch: '+name)
    panel=MarketPanel(PANEL)
    check(panel.training_audit()==audit['training_audit'],'Training audit mismatch')
    from st_v2.data import Data
    data=Data(PANEL)
    x,y,m=next(data.batches('val',60,1))
    check(x.shape[1:]==(60,panel.shape['nodes'],56) and y.shape[1:]==(4,32),'Loader mismatch')
    print('US Market V1 verified',data.shape,PANEL,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if not args.verify and not PANEL.exists():
        RAW.mkdir(parents=True,exist_ok=True)
        for name in FILES:
            print('Checking',name,flush=True)
            fetch(name)
        build()
    verify()
