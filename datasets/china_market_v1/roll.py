"""Server-side diagnostic only. Never writes to the training panel."""
import csv
import datetime as dt
import fcntl
import time

import numpy as np
import pandas as pd

from audit import read, as_float
from fetch import ROOT, MARKETS, VENUES, dates, number, write
from probe import direct, ResponseError

START, END = '2015-01-01', '2026-12-20'


def prices(sym, cache, api):
    path = cache/f'{sym}0.csv'
    if path.exists():
        df = pd.read_csv(path)
    else:
        for attempt in range(3):
            time.sleep(2**attempt)
            try:
                df = api(sym+'0')
                break
            except Exception as exc:
                code = getattr(getattr(exc,'response',None),'status_code',None)
                if code in (401,403,412,429):
                    raise ResponseError(f'HTTP {code}') from None
                if attempt == 2:
                    raise
    if 'symbol' in df and not df.symbol.eq(sym+'0').all():
        raise ValueError('合约错配')
    df = df.copy()
    df['date'] = dates(df.date)
    if df.date.isna().any() or df.date.duplicated().any():
        raise ValueError('日期缺失或重复')
    df = df[df.date.between(START,END)].sort_values('date')
    for field in ['volume','hold','close']:
        df[field] = number(df[field])
        if not df[field].gt(0).any():
            raise ValueError('无有效'+field)
    if not path.exists():
        write(df,path)
    return {r.date:(r.volume,r.hold,r.close) for r in df.itertuples() if r.close>0}


def books(path, venue, day):
    result = {}
    if not path.exists():
        return result
    with path.open(encoding='utf-8-sig',newline='') as fp:
        reader = csv.DictReader(fp)
        if not {'volume','open_interest','close'}.issubset(reader.fieldnames or []):
            raise ValueError('逐合约文件缺少成交量、持仓量或收盘价 '+day)
        for r in reader:
            sym, key = r['product'], int(r['delivery'])
            book = result.setdefault(sym,{})
            if MARKETS.get(sym)!=venue or r['date']!=day or key in book:
                raise ValueError('逐合约主键异常 '+day)
            book[key] = tuple(as_float(r[c]) for c in ('volume','open_interest','close'))
    return result


def identify(quote, book):
    # Use no price information to choose the delivery month.
    if quote is None:
        return None,'no_sina'
    if not book:
        return None,'no_exchange'
    v,h,_ = quote
    if not (v>0 and h>0):
        return None,'no_activity'
    hits = [(k,scale) for k,(vol,oi,_) in book.items() for scale in (1,2,0.5)
            if vol==v*scale and oi==h*scale]
    if len(hits)!=1:
        return None,'ambiguous' if hits else 'unmatched'
    return hits[0][0],str(hits[0][1])


def trace(series, raw, venue, days):
    rows = {s:[] for s in series}
    previous = {}
    for day in days:
        current = books(raw/venue/(day+'.csv'),venue,day)
        for sym, quotes in series.items():
            book = current.get(sym,{})
            q = quotes.get(day)
            key, why = identify(q,book)
            close = q[2] if q else np.nan
            px = book[key][2] if key else np.nan
            prior = previous.get(sym,{}).get(key)
            before = prior[2] if prior and prior[0]>0 else np.nan
            rows[sym].append((day,close,key,why,px,before))
        previous = current
    return rows


def compare(rows):
    d = pd.DataFrame(rows,columns=['date','sina','contract','match','close','prior']).set_index('date')
    d[['close','prior']] = d[['close','prior']].astype(float).where(lambda x: x.gt(0) & np.isfinite(x))
    d['previous_contract'] = d.contract.shift()
    known = d.contract.notna() & d.previous_contract.notna()
    d['switch'] = known & d.contract.ne(d.previous_contract)
    d['sina1'] = d.sina/d.sina.shift()-1
    d['same1'] = (d.close/d.prior-1).where(known)
    d['gap'] = (d.prior/d.close.shift()-1).where(known)
    d['raw1'] = (d.close/d.close.shift()-1).where(known)
    d['diff1_bp'] = (d.sina1-d.same1).abs()*10000
    d['raw_diff_bp'] = (d.sina1-d.raw1).abs()*10000
    # Forward window at origin t uses precisely the five increments t+1 ... t+5.
    for field in ['sina','same']:
        d[field+'5'] = (1+d[field+'1']).rolling(5).apply(np.prod,raw=True).shift(-5)-1
    d['diff5_bp'] = (d.sina5-d.same5).abs()*10000
    d['switches5'] = d.switch.astype(int).rolling(5).sum().shift(-5)
    d['evidence'] = ''
    material = d.switch & d.gap.abs().ge(.005) & d.diff1_bp.notna()
    d.loc[material,'evidence'] = 'other'
    d.loc[material & d.raw_diff_bp.le(1) & d.diff1_bp.gt(1),'evidence'] = 'raw_splice'
    d.loc[material & d.diff1_bp.le(1) & d.raw_diff_bp.gt(1),'evidence'] = 'same_contract'
    return d


def stats(d):
    switched = d.loc[d.switch,'diff1_bp'].dropna()
    normal = d.loc[~d.switch,'diff1_bp'].dropna()
    near = d.loc[d.switches5.gt(0),'diff5_bp'].dropna()
    far = d.loc[d.switches5.eq(0),'diff5_bp'].dropna()
    return dict(sina_days=d.sina.count(),matched=d.contract.count(),
                match_pct=100*d.contract.count()/max(1,d.sina.count()),switches=int(d.switch.sum()),
                compared=len(switched),material=int(d.evidence.ne('').sum()),
                raw=int(d.evidence.eq('raw_splice').sum()),same=int(d.evidence.eq('same_contract').sum()),
                other=int(d.evidence.eq('other').sum()),roll1_bp=switched.mean(),normal1_bp=normal.mean(),
                roll5_n=len(near),roll5_bp=near.mean(),roll5_p95_bp=near.quantile(.95),
                normal5_n=len(far),normal5_bp=far.mean())


def run(root, out, api):
    days = read(root/f'snapshot_{END}_repair/calendar.csv').loc[START:END].index
    if len(days)<6:
        raise ValueError('交易日历过短')
    print('检验区间',days[0],days[-1],'报告目录',out)
    cache = root/'roll_check'/f'cache_{START}_{END}'
    results, failed, summary = [], [], []
    for venue, products in VENUES.items():
        if venue=='DCE':
            continue
        series = {}
        for sym in products.split():
            try:
                series[sym] = prices(sym,cache,api)
                print(sym,'新浪连续收盘价',len(series[sym]),'行')
            except Exception as exc:
                error = str(exc) if isinstance(exc,ResponseError) else type(exc).__name__
                print(sym,'获取失败',error)
                failed.append((sym,error))
        if not series:
            continue
        print(venue,'正在逐日核对合约')
        rows = trace(series,root/'raw/contracts',venue,days)
        for sym, values in rows.items():
            d = compare(values)
            d['symbol'] = sym
            results.append(d)
            info = stats(d)
            summary.append(dict(venue=venue,symbol=sym,**info))
            write(d.reset_index(),out/'daily'/f'{sym}.csv')
            print(f'{sym} 唯一匹配 {info["match_pct"]:.1f}% 可比换月 {info["compared"]} '
                  f'明显价差 {info["material"]} 接近拼接 {info["raw"]} 接近同合约 {info["same"]} '
                  f'跨换月5日平均绝对差 {info["roll5_bp"]:.2f} bp')
        write(pd.DataFrame(summary),out/'summary.csv')
    write(pd.DataFrame(failed,columns=['symbol','error']),out/'failed.csv')
    if not results:
        raise RuntimeError('没有可检查的新浪数据')
    all_days = pd.concat(results)
    write(all_days[all_days.switch].reset_index(),out/'switches.csv')
    overall = stats(all_days)
    write(pd.DataFrame([overall]),out/'overall.csv')
    print('检验结束，获取成功',len(results),'/',sum(len(v.split()) for k,v in VENUES.items() if k!='DCE'),'失败',len(failed),'有可比换月的品种',
          sum(x['compared']>0 for x in summary))
    print(f'整体匹配率 {overall["match_pct"]:.1f}% 可比换月 {overall["compared"]} / 识别切换 {overall["switches"]}')
    print('价差至少50 bp 的可比换月',overall['material'],'接近直接拼接',overall['raw'],
          '接近同合约',overall['same'],'其他',overall['other'])
    print('平均绝对差（bp，100 bp 等于1个百分点）')
    print(f'1日 换月 {overall["roll1_bp"]:.2f} 非换月 {overall["normal1_bp"]:.2f}')
    print(f'5日 跨换月 {overall["roll5_bp"]:.2f}（{overall["roll5_n"]}个） '
          f'未跨换月 {overall["normal5_bp"]:.2f}（{overall["normal5_n"]}个）')
    if overall['raw']:
        print('发现与未调整拼接一致的换月事件，不建议直接统一使用连续 Close。')
    else:
        print('未检出明确拼接证据，不能据此认定已复权。')
    print('结果仅适用于成功匹配的样本，未直接检验大商所18个品种。报告目录',out)
    return int(bool(failed) or any(not x['compared'] for x in summary))


if __name__=='__main__':
    root = ROOT/'runs/2007-01-31'
    folder = root/'roll_check'
    with (root/'.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        folder.mkdir(exist_ok=True)
        with (folder/'.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            out = folder/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            out.mkdir()
            raise SystemExit(run(root,out,direct))
