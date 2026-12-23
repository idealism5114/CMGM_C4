"""Small, isolated Sina expired-contract probe. Never writes to the market panel."""
import argparse
import datetime as dt
import re
import signal
import time

import pandas as pd

from fetch import MARKETS, ROOT, number, write

SAMPLE = ('M1505', 'I1609', 'JD1805', 'JM2009', 'LH2309', 'C2505')


def contract(value):
    value = value.upper()
    match = re.fullmatch(r'([A-Z]+)\d{2}(0[1-9]|1[0-2])', value)
    if not match or MARKETS.get(match[1]) != 'DCE':
        raise argparse.ArgumentTypeError('请输入大商所具体月份合约，例如 M1505')
    return value


def inspect(symbol, frame, calendar):
    result = dict(symbol=symbol, status='失败', rows=len(frame), first='', last='',
                  valid_settle=0, valid_hold=0, positive_hold=0, usable=0,
                  duplicates=0, gaps=None, off_calendar=None, reason='')
    if frame.empty:
        return dict(result, reason='空响应')
    missing = {'date','settle','hold'} - set(frame.columns)
    if missing:
        return dict(result, reason='缺字段 '+','.join(sorted(missing)))
    dates = pd.to_datetime(frame.date.astype(str), errors='coerce').dt.normalize()
    settle = number(frame.settle)
    hold = number(frame.hold)
    valid = dates.notna() & settle.gt(0) & hold.gt(0)
    result.update(valid_settle=int(settle.gt(0).sum()), valid_hold=int(hold.ge(0).sum()),
                  positive_hold=int(hold.gt(0).sum()), usable=int(valid.sum()),
                  duplicates=int(dates.dropna().duplicated().sum()))
    if dates.isna().all():
        return dict(result, reason='无有效日期')
    start, end = dates.min(), dates.max()
    result.update(first=str(start.date()), last=str(end.date()))
    month = pd.Timestamp('20'+symbol[-4:-2]+'-'+symbol[-2:]+'-01')
    if end >= month + pd.DateOffset(months=1) or start < month - pd.DateOffset(years=2):
        return dict(result, reason='返回日期与合约月份不符，需排查串码')
    if 'symbol' in frame and not frame.symbol.astype(str).str.upper().eq(symbol).all():
        return dict(result, reason='返回合约代码不符')
    if not valid.any():
        return dict(result, reason='无同日有效结算价和正持仓')
    flags = []
    if dates.isna().any() or result['duplicates']:
        flags.append('日期无效或重复')
    if result['valid_settle'] != len(frame) or result['valid_hold'] != len(frame):
        flags.append('结算价或持仓存在无效值')
    if end < month - pd.DateOffset(months=1) or dates[valid].nunique()<60:
        flags.append('末日偏早或有效交易日少于60')
    if calendar is not None:
        ref = calendar[(calendar>=start) & (calendar<=end)]
        result['gaps'] = len(ref.difference(dates.dropna()))
        result['off_calendar'] = len(pd.DatetimeIndex(dates.dropna()).difference(calendar))
        if result['gaps'] or result['off_calendar']:
            flags.append('与参考日历有差异')
    return dict(result, status='需复核' if flags else '初筛通过', reason='，'.join(flags))


def timeout(*_):
    raise TimeoutError('请求超时')


def probe(api, symbols, out, calendar=None, retries=2, seconds=45, pause=1):
    results = []
    for i, symbol in enumerate(symbols,1):
        for attempt in range(retries+1):
            try:
                signal.alarm(seconds)
                try:
                    frame = api(symbol=symbol)
                finally:
                    signal.alarm(0)
                if frame is None or frame.empty:
                    raise ValueError('空响应')
            except Exception as exc:
                code = getattr(getattr(exc,'response',None),'status_code',None)
                reason = '空响应' if str(exc)=='空响应' else type(exc).__name__
                if code:
                    reason += f' HTTP {code}'
                if attempt == retries or code in (401,403,412,429):
                    row = dict(symbol=symbol,status='失败',rows=0,reason=reason)
                    break
                print(symbol,reason,'重试',attempt+1)
                time.sleep(pause*2**attempt)
                continue
            write(frame,out/(symbol+'.csv'))
            try:
                row = inspect(symbol,frame,calendar)
            except Exception as exc:
                row = dict(symbol=symbol,status='失败',rows=len(frame),
                           reason='解析异常 '+type(exc).__name__)
            break
        row['attempts'] = attempt+1
        results.append(row)
        write(pd.DataFrame(results),out/'summary.csv')
        print(f'[{i}/{len(symbols)}] {symbol} {row["status"]} {row["rows"]}行',
              row.get('first',''),row.get('last',''),
              '有效结算价',row.get('valid_settle',0),'正持仓',row.get('positive_hold',0),
              '同日有效',row.get('usable',0),'日历缺口',row.get('gaps'),row['reason'])
        if i<len(symbols):
            time.sleep(pause)
    counts = pd.DataFrame(results).status.value_counts()
    print('检测结束', ' '.join(f'{k} {counts.get(k,0)}' for k in ('初筛通过','需复核','失败')))
    print('结果',out/'summary.csv')
    return int(counts.get('初筛通过',0)!=len(symbols))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('symbols',nargs='*',type=contract,default=SAMPLE)
    args = parser.parse_args()
    import akshare as ak
    root = ROOT/'runs'
    out = root/'sina_probe'/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('开始逐合约检测',out,'AKShare',getattr(ak,'__version__','未知'))
    path = root/'2007-01-31/snapshot_2026-12-20_repair/calendar.csv'
    calendar = None
    if path.exists():
        calendar = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path).date))
        print('参考日历',path)
    else:
        print('未找到参考日历，跳过缺日对照')
    signal.signal(signal.SIGALRM,timeout)
    return probe(ak.futures_zh_daily_sina,list(dict.fromkeys(args.symbols)),out,calendar)


if __name__=='__main__':
    raise SystemExit(main())
