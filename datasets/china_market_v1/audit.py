"""Offline diagnostics for China-Market V1. No downloads or changes to the source snapshot."""
import argparse
import csv
import datetime as dt
import fcntl
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fetch import ROOT, BONDS, VENUES, MARKETS, spreads


def read(path):
    df = pd.read_csv(path, dtype={'date': str})
    if df.date.isna().any() or df.date.duplicated().any():
        raise ValueError(f'空日期或重复日期 {path}')
    if not pd.to_datetime(df.date, format='%Y-%m-%d').dt.strftime('%Y-%m-%d').eq(df.date).all():
        raise ValueError(f'日期格式错误 {path}')
    return df.set_index('date').sort_index()


def numeric(col):
    return pd.to_numeric(col, errors='coerce').replace([np.inf, -np.inf], np.nan)


def coverage(s):
    first = s.first_valid_index()
    window = s.loc[first:] if first else s
    return dict(first=first, last=s.last_valid_index(), valid=s.count(),
                missing_after_start=window.isna().sum(), coverage_pct=100*window.notna().mean())


def stocks(snapshot, raw, days, out):
    m = pd.read_csv(snapshot/'members.csv', usecols=['date', 'code'])
    if (m.isna().any().any() or m.duplicated().any() or not m.date.isin(days).all()
            or not m.code.str.fullmatch(r'(sh|sz)\.\d{6}').all()):
        raise ValueError('成分股日期、代码或主键异常')
    daily = pd.DataFrame(0, index=days, columns=['members','active','suspended','absent','invalid'])
    rows = []
    for code, g in m.groupby('code'):
        dates = pd.Index(g.date.sort_values())
        path = raw/'stock'/f'{code}_{dates[0]}_{dates[-1]}.csv'
        d = read(path) if path.exists() else pd.DataFrame(columns=['code','close','tradestatus'])
        if not d.code.eq(code).all():
            raise ValueError(f'股票代码错配 {path}')
        x = d.reindex(dates)
        status = numeric(x.tradestatus)
        active = status.eq(1) & numeric(x.close).gt(0)
        suspended = status.eq(0)
        absent = ~dates.isin(d.index)
        invalid = ~(active | suspended | absent)
        counts = pd.DataFrame(dict(members=1, active=active, suspended=suspended,
                                   absent=absent, invalid=invalid), index=dates).astype(int)
        daily.loc[dates] = daily.loc[dates].to_numpy() + counts.to_numpy()
        rows.append(dict(code=code, first=dates[0], last=dates[-1], **counts.sum().to_dict(),
                         active_pct=100*active.mean(), file_missing=not path.exists()))
        if len(rows)%300 == 0:
            print('已检查股票',len(rows))
    pd.DataFrame(rows).sort_values('active_pct').to_csv(out/'stocks.csv',index=False)
    daily.to_csv(out/'stock_daily.csv')
    total = daily.sum()
    print(f'股票 {len(rows)} 只，成分股日 {total.members}，正常交易 {total.active/total.members:.2%}，'
          f'明确停牌 {total.suspended}，缺记录 {total.absent}，无效 {total.invalid}，'
          f'成分数不等于500的日期 {daily.members.ne(500).sum()}')


def bonds(snapshot, days, out):
    df = read(snapshot/'bonds.csv').reindex(columns=BONDS).apply(numeric)
    aligned = df.reindex(days)
    expected = spreads(aligned.copy())
    rows = []
    for name, s in aligned.items():
        mismatch = ~np.isclose(s, expected[name], atol=1e-6, rtol=0, equal_nan=True)
        rows.append(dict(node=name, **coverage(s), off_calendar=df[name].count()-s.count(),
                         spread_errors=mismatch.sum()))
    report = pd.DataFrame(rows)
    report.to_csv(out/'bonds.csv',index=False)
    print('债券有记录',int(report.valid.gt(0).sum()),'/',len(rows),'利差不一致',report.spread_errors.sum(),
          '全空',','.join(report.loc[report.valid.eq(0),'node']))


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def rebuild(raw, venue, days):
    # Independent streaming replay of the previous-day open-interest rule.
    prev, held, records = {}, {}, []
    for day in days:
        path = raw/'contracts'/venue/(day+'.csv')
        quotes = {}
        if path.exists():
            with path.open(encoding='utf-8-sig', newline='') as fp:
                for row in csv.DictReader(fp):
                    sym = row['product']
                    if row['date'] != day or MARKETS.get(sym) != venue:
                        raise ValueError(f'原始合约日期或品种错配 {path}')
                    key = int(row['delivery'])
                    book = quotes.setdefault(sym,{})
                    if key in book:
                        raise ValueError(f'重复合约 {sym} {key} {day}')
                    book[key] = (as_float(row['settle']), as_float(row['open_interest']))
        month = int(day[:7].replace('-',''))
        new_held = {}
        for sym, book in quotes.items():
            prior = prev.get(sym,{})
            old = held.get(sym)
            pool = [(oi,-k) for k,(px,oi) in prior.items()
                    if math.isfinite(px) and px>0 and oi>0 and k>month and k>=(old or 0)]
            pick = -max(pool)[1] if pool else None
            before = prior[pick][0] if pick else np.nan
            after = book.get(pick,(np.nan,0))[0]
            if math.isfinite(after) and after>0:
                new_held[sym] = pick
            else:
                after = np.nan
            roll = int(bool(old and pick and old!=pick))
            gap = before/prior[old][0]-1 if roll else np.nan
            records.append((sym,day,pick,old,roll,before,after,after/before-1,gap))
        prev,held = quotes,new_held
    return pd.DataFrame(records,columns=['product','date','contract','previous_contract','roll',
                                         'prior_settle','settle','daily_return','roll_gap'])


def check_chain(d, ref):
    mismatch = pd.Series(~d.index.isin(ref.index), index=d.index)
    for col in ref.columns.drop('roll_gap'):
        mismatch |= ~np.isclose(numeric(d[col]),ref[col].reindex(d.index),
                                atol=1e-10,rtol=1e-9,equal_nan=True)
    return mismatch


def futures(snapshot, raw, days, end, out):
    summary, events, returns = [], [], {}
    for venue, symbols in VENUES.items():
        proxy = venue=='DCE'
        print('检查期货',venue,'新浪连续行情' if proxy else '复算原始合约与换月')
        if not proxy:
            table = rebuild(raw,venue,days)
        for sym in symbols.split():
            path = raw/'sina_continuous'/f'{sym}0_{end}.csv' if proxy else snapshot/'continuous'/f'{sym}.csv'
            roll = pd.Series(False,index=days)
            bad = pd.Series(False,index=days)
            off = 0
            if proxy:
                px = pd.Series(np.nan,index=days)
                if path.exists():
                    frame = read(path)
                    if not (frame.symbol.eq(sym+'0') & frame.source.eq('sina')).all():
                        raise ValueError(f'连续行情代码错配 {path}')
                    off = (~frame.index.isin(days)).sum()
                    px = numeric(frame.close).reindex(days)
                    px = px.where(px>0)
                ret = px/px.shift()-1
            else:
                ref = table.loc[table['product'].eq(sym)].drop(columns='product').set_index('date')
                ret = pd.Series(np.nan,index=days)
                if path.exists():
                    frame = read(path)
                    if not frame.index.isin(days).all():
                        raise ValueError(f'合约日期超出日历 {path}')
                    bad.loc[frame.index] = check_chain(frame,ref)
                    roll = numeric(frame['roll']).reindex(days).eq(1)
                    ret = numeric(frame.daily_return).reindex(days)
                    bad.loc[ref.index.difference(frame.index)] = True
                else:
                    bad.loc[ref.index] = True
                ret = ret.mask(bad)
            returns[sym] = ret
            jump = ret.abs().ge(.10)
            print(sym,'有效日收益',ret.count(),'首日',ret.first_valid_index(),
                  '换月',int(roll.sum()) if not proxy else '未知','异常候选',int(jump.sum()),
                  '复算不符',int(bad.sum()) if not proxy else '不可核验')
            for date in days[roll | bad | jump]:
                info = ref.loc[date] if not proxy and date in ref.index else {}
                events.append((sym,date,ret[date],None if proxy else roll[date],bad[date],jump[date],proxy,
                               info.get('previous_contract'),info.get('contract'),info.get('roll_gap')))
            summary.append(dict(symbol=sym,venue=venue,source='sina_close' if proxy else 'contract_settle',
                                file_missing=not path.exists(),**coverage(ret),off_calendar=off,
                                rolls=None if proxy else roll.sum(), mismatch=bad.sum(),
                                jumps_10pct=jump.sum(), max_abs_return=ret.abs().max()))
    report = pd.DataFrame(summary)
    report.to_csv(out/'futures.csv',index=False)
    pd.DataFrame(events,columns=['symbol','date','return','roll','mismatch','jump_10pct',
                                 'unverified_proxy','previous_contract','contract','roll_gap']).to_csv(out/'events.csv',index=False)
    for source,group in report.groupby('source'):
        print(source,'有收益记录',group.valid.gt(0).sum(),'/',len(group),'绝对涨跌≥10%',group.jumps_10pct.sum(),
              '复算不符',group.mismatch.sum() if source=='contract_settle' else '无法核验换月')
    return pd.DataFrame(returns,index=days)


def windows(ret, val, test, out):
    # t-59..t input and t+1..t+5 label. Historical context may precede a split.
    valid = ret.notna().astype(int)
    history = valid.rolling(60).sum().eq(60)
    future = valid.rolling(5).sum().shift(-5).eq(5)
    dates = ret.index
    boundary = np.select([dates<val,dates<test],['train','val'],default='test')
    same = pd.Series(boundary,index=dates)
    inside = same.eq(same.shift(-5))
    usable = (history & future).mul(inside,axis=0)
    counts = usable.groupby(same).sum().T.reindex(columns=['train','val','test'],fill_value=0)
    counts.index.name = 'symbol'
    counts['source'] = ['sina_close' if MARKETS[c]=='DCE' else 'contract_settle' for c in counts.index]
    counts.to_csv(out/'samples_by_symbol.csv')
    rows = []
    def metrics(name, mask):
        part = usable.loc[mask]
        result = dict(period=name, origins=len(part), any_valid=int(part.any(axis=1).sum()),
                      all_valid=int(part.all(axis=1).sum()), targets=int(part.any().sum()))
        for src in ['contract_settle','sina_close']:
            result[src] = int(part.loc[:,counts.source.eq(src)].to_numpy().sum())
        return result
    for period in ['train','val','test']:
        rows.append(metrics(period,same.eq(period)))
    print('60日连续收益历史 + 未来5日完整收益，按商品×日期统计；新浪列仅估算')
    print(pd.DataFrame(rows).to_string(index=False))
    years = dates.str[:4]
    for year in sorted(set(years)):
        rows.append(metrics(year,years==year))
    pd.DataFrame(rows).to_csv(out/'samples.csv',index=False)
    candidates = []
    for year in sorted(set(years[dates<val])):
        mask = same.eq('train') & (years>=year)
        row = metrics(year,mask)
        # Compare only origins with enough global calendar dates for the window.
        n = (mask & inside & (np.arange(len(dates))>=59)).sum()
        row['eligible_origins'] = n
        row['coverage_pct'] = 100*usable.loc[mask].to_numpy().sum()/(n*len(ret.columns)) if n else None
        candidates.append(row)
    pd.DataFrame(candidates).to_csv(out/'train_starts.csv',index=False)
    return usable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start',default='2007-01-31')
    parser.add_argument('--end',default='2026-12-20')
    parser.add_argument('--val',default='2023-01-01')
    parser.add_argument('--test',default='2025-01-01')
    args = parser.parse_args()
    start,val,test,end = [dt.date.fromisoformat(v).isoformat() for v in
                          (args.start,args.val,args.test,args.end)]
    if not start<val<test<=end:
        parser.error('日期顺序应为 start < val < test <= end')
    root = ROOT/'runs'/start
    snapshot = root/('snapshot_'+end+'_repair')
    raw = root/'raw'
    print('开始离线审计',snapshot)
    with (root/'.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        days = read(snapshot/'calendar.csv').index
        if days.empty or days.min()<start or days.max()>end:
            raise ValueError('参考日历范围异常')
        out = root/'audits'/(snapshot.name+'_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        out.mkdir(parents=True)
        print('报告目录',out)
        print('日历',days[0],days[-1],len(days),'验证起点',val,'测试起点',test)
        (out/'settings.txt').write_text(f'{snapshot}\n{vars(args)}\n',encoding='utf8')
        stocks(snapshot,raw,days,out)
        bonds(snapshot,days,out)
        ret = futures(snapshot,raw,days,end,out)
        windows(ret,val,test,out)
        print('审计结束，报告目录',out)
        print('新浪连续行情换月未核验。样本数仅供划分参考，不代表通过训练验收。')


if __name__=='__main__':
    main()
