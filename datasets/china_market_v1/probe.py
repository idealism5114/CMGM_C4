"""Small, isolated Sina expired-contract probe. Never writes to the market panel."""
import argparse
import datetime as dt
import json
import re
import signal
import time

import pandas as pd

from fetch import MARKETS, ROOT, number, write

SAMPLE = ('M1505', 'I1609', 'JD1805', 'JM2009', 'LH2309', 'C2505')
CONTROLS = ('M2005','M2505','I2009','I2509','JD2005','JD2505','JM1809','JM2509')
# Same public endpoint and short field names as AKShare futures_zh_daily_sina.
URL = ('https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_V21052021_4_12='
       '/InnerFuturesNewService.getDailyKLine')
FIELDS = dict(d='date',o='open',h='high',l='low',c='close',v='volume',p='hold',s='settle')


class ResponseError(ValueError):
    pass


def parse_payload(text):
    body = text.strip()
    if not body:
        raise ResponseError('HTTP正文为空')
    if body.startswith('<'):
        raise ResponseError('返回网页，非行情')
    match = re.search(r'=\s*\((.*)\)\s*;?\s*$', body, re.S)
    try:
        records = json.loads(match[1] if match else body)
    except json.JSONDecodeError:
        raise ResponseError('无法解析JSON或JSONP') from None
    if records is None or records == []:
        raise ResponseError('接口返回null或空数组')
    if not isinstance(records,list) or not all(isinstance(r,dict) for r in records):
        raise ResponseError('返回结构不是行情记录列表')
    frame = pd.DataFrame(records)
    known = [c for c in frame if c in FIELDS or c in FIELDS.values() or c=='symbol']
    frame = frame[known].rename(columns=FIELDS)
    if not len(known) or frame.columns.duplicated().any():
        raise ResponseError('无法识别行情字段或字段冲突')
    return frame


def direct(symbol):
    import requests
    response = requests.get(URL,params={'symbol':symbol,'type':'2021_04_12'},timeout=(8,25))
    response.raise_for_status()
    return parse_payload(response.text)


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
    result.update(first_settle=dates[settle.gt(0)].min(),last_settle=dates[settle.gt(0)].max(),
                  zero_settle=int(settle.eq(0).sum()),missing_settle=int(settle.isna().sum()),
                  bad_settle_positive_hold=int((~settle.gt(0) & hold.gt(0)).sum()))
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
                reason = str(exc) if isinstance(exc,ResponseError) or str(exc)=='空响应' else type(exc).__name__
                if isinstance(exc,KeyError):
                    cols = [c for c in FIELDS.values() if repr(c) in str(exc)]
                    reason += ' '+','.join(cols)+'，可用 --diagnose 核查响应'
                if code:
                    reason += f' HTTP {code}'
                if attempt == retries or code in (401,403,412,429) or isinstance(exc,(KeyError,ResponseError)):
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
            row['absent_fields'] = ','.join(c for c in FIELDS.values() if c not in frame)
            if row['absent_fields'] and row['status']=='初筛通过':
                row.update(status='需复核',reason='缺少非核心字段 '+row['absent_fields'])
            break
        row['attempts'] = attempt+1
        results.append(row)
        write(pd.DataFrame(results),out/'summary.csv')
        print(f'[{i}/{len(symbols)}] {symbol} {row["status"]} {row["rows"]}行',
              row.get('first',''),row.get('last',''),
              '有效结算价',row.get('valid_settle',0),'正持仓',row.get('positive_hold',0),
              '同日有效',row.get('usable',0),'日历缺口',row.get('gaps'),row['reason'])
        if 'first_settle' in row:
            print('  首个有效结算日',str(row['first_settle'])[:10],'零值',row['zero_settle'],
                  '缺失或非数值',row['missing_settle'],'有持仓但无有效结算价',row['bad_settle_positive_hold'])
        if i<len(symbols):
            time.sleep(pause)
    counts = pd.DataFrame(results).status.value_counts()
    print('检测结束', ' '.join(f'{k} {counts.get(k,0)}' for k in ('初筛通过','需复核','失败')))
    print('结果',out/'summary.csv')
    return int(counts.get('初筛通过',0)!=len(symbols))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnose',action='store_true',help='直接检查新浪响应，默认增加同品种跨年对照')
    parser.add_argument('symbols',nargs='*',type=contract)
    args = parser.parse_args()
    import akshare as ak
    root = ROOT/'runs'
    out = root/('sina_diagnose' if args.diagnose else 'sina_probe')/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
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
    symbols = args.symbols or (SAMPLE+CONTROLS if args.diagnose else SAMPLE)
    api = direct if args.diagnose else ak.futures_zh_daily_sina
    return probe(api,list(dict.fromkeys(symbols)),out,calendar)


if __name__=='__main__':
    raise SystemExit(main())
