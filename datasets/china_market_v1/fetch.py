"""Server-only collection. Every saved row comes from a public feed or a documented calculation."""
import argparse
import datetime as dt
import fcntl
import importlib.metadata
import json
from io import StringIO
import os
from pathlib import Path
import re
import signal
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
VENUES = {
 'SHFE':'AU AG CU AL ZN PB NI SN RB HC FU BU RU',
 'INE':'SC LU',
 'DCE':'I J JM PG L V PP EG EB A B M Y P C CS JD LH',
 'CZCE':'SF SM TA MA FG SA UR OI RM CF SR AP CJ PK'}
MARKETS = {s:v for v,symbols in VENUES.items() for s in symbols.split()}
TERMS = ['3M','6M','1Y','3Y','5Y','7Y','10Y','30Y']
CURVES = {'GOV':TERMS,'BANK':TERMS[:5],'NOTE':TERMS[:5],'CORP':['1Y','3Y','5Y','7Y','10Y']}
WEALTH = ['0-1Y','1-3Y','3-5Y','5Y','7Y','7-10Y','10Y']
BONDS = [f'{c}_{t}' for c,terms in CURVES.items() for t in terms]+['WEALTH_'+t for t in WEALTH]
BONDS += [f'{s}_{y}Y' for s in ('TERM','CREDIT') for y in (1,3,5)]
assert len(MARKETS)==47 and len(set(BONDS))==36


def write(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.part')
    df.to_csv(tmp,index=False)
    os.replace(tmp,path)


def dates(col):
    return pd.to_datetime(col.astype(str).str.replace(r'\.0$','',regex=True),errors='raise').dt.strftime('%Y-%m-%d')


def number(col):
    return pd.to_numeric(col.astype(str).str.replace(',','',regex=False),errors='coerce').replace([np.inf,-np.inf],np.nan)


def futures_frame(df,venue,day):
    if df.empty:
        raise ValueError('交易所未返回行情')
    df=df.copy()
    df.columns=df.columns.str.lower()
    if 'date' not in df or not dates(df.date).eq(day).all():
        raise ValueError('交易日期不符')
    df['date']=day
    parts=df.symbol.astype(str).str.upper().str.strip().str.extract(r'^([A-Z]+)([0-9]{3,4})$')
    df['product']=parts[0].replace({'ME':'MA','RO':'OI'} if venue=='CZCE' else {})
    df=df[df['product'].isin(VENUES[venue].split())].copy()
    suffix=parts.loc[df.index,1]
    # CZCE YMM: find a delivery year near the trading year, including decade boundaries.
    yr=int(day[:4])
    month=suffix.str[-2:].astype(int)
    year=suffix.str[:-2].astype(int)
    mod=np.where(suffix.str.len()==3,10,100)
    year=yr+(year-yr+1)%mod-1
    if not month.between(1,12).all() or not year.between(yr-1,yr+5).all():
        raise ValueError('合约年月异常')
    df['delivery']=year*100+month
    for c in ('settle','open_interest','volume','open','high','low','close','turnover','pre_settle'):
        if c in df:
            df[c]=number(df[c])
    if df.duplicated(['product','delivery']).any():
        raise ValueError('重复合约代码')
    if not ((df.settle>0)&(df.open_interest>0)).any():
        raise ValueError('无有效目标合约结算价和持仓量')
    return df


def chain(frame,calendar):
    """At close t-1 choose a contract for t. Never compare different maturities."""
    rows=[]
    prev={}
    held=None
    level=np.nan
    segment=0
    pos={d:i for i,d in enumerate(calendar)}
    last=-2
    for day,g in frame.groupby('date',sort=True):
        if pos[day]!=last+1:
            prev,held={},None
        last=pos[day]
        quotes={int(r.delivery):r for r in g.itertuples() if r.settle>0}
        month=int(day[:7].replace('-',''))
        pool=[k for k,r in prev.items() if k>month and r.open_interest>0 and (held is None or k>=held)]
        pick=max(pool,key=lambda k:(prev[k].open_interest,-k)) if pool else None
        ok=pick in quotes and pick in prev
        roll=held is not None and pick is not None and held!=pick
        ret=quotes[pick].settle/prev[pick].settle-1 if ok else np.nan
        if ok:
            level*=1+ret
        else:
            segment+=1
            level=100. if quotes else np.nan
        rows.append(dict(date=day,contract=pick,previous_contract=held,roll=int(roll),
                         prior_settle=prev[pick].settle if pick in prev else np.nan,
                         settle=quotes[pick].settle if ok else np.nan,daily_return=ret,
                         segment=segment if quotes else -1,continuous_index=level))
        held=pick if ok else None
        prev=quotes
    return pd.DataFrame(rows)


def curves(df):
    result=[]
    for kind,pattern in [('GOV','国债收益率曲线'),('BANK','商业银行普通债收益率曲线'),('NOTE','中短期票据收益率曲线')]:
        name=df['曲线名称'].astype(str)
        g=df[name.str.contains(pattern)&(name.str.contains('AAA') if kind!='GOV' else True)]
        for term in CURVES[kind]:
            col=term.replace('M','月').replace('Y','年')
            result.append(pd.DataFrame(dict(date=dates(g['日期']),node=kind+'_'+term,value=number(g[col]))))
    return pd.concat(result,ignore_index=True).dropna()


def corporate(df):
    d=pd.DataFrame(dict(date=dates(df['日期']),term=number(df['期限']),value=number(df['到期收益率']))).dropna()
    d=d[d.term.isin([1,3,5,7,10])].copy()
    d['node']='CORP_'+d.term.astype(int).astype(str)+'Y'
    return d[['date','node','value']]


def parse_enterprise(html,day):
    from bs4 import BeautifulSoup
    body=BeautifulSoup(html,'html.parser')
    text=re.sub(r'\s+','',body.get_text())
    stamp=re.search(r'数据时间[:：](\d{4})[年/-](\d{1,2})[月/-](\d{1,2})',text)
    if not stamp or dt.date(*map(int,stamp.groups())).isoformat()!=day:
        raise ValueError('中债页面未确认指定历史日期')
    for tab in pd.read_html(StringIO(html),header=0):
        if '曲线名称' not in tab:
            continue
        row=tab[tab['曲线名称'].astype(str).str.replace(r'\s+','',regex=True).str.fullmatch(r'(?:中债)?企业债AAA(?:[(（]%[)）])?')]
        if len(row)==1:
            return pd.DataFrame([dict(date=day,node='CORP_'+t,value=number(row[t.replace('Y','年')]).iloc[0])
                                 for t in CURVES['CORP']]).dropna()
    raise ValueError('无明确企业债AAA行')


def enterprise(day):
    import requests
    url='https://yield.chinabond.com.cn/cbweb-mn/graph/financial_time'
    response=requests.get(url,params={'date':day},timeout=20)
    response.raise_for_status()
    return parse_enterprise(response.content.decode('utf-8'),day)


def spreads(wide):
    wide=wide.reindex(columns=BONDS)
    for y in ('1Y','3Y','5Y'):
        wide['TERM_'+y]=(wide.GOV_10Y-wide['GOV_'+y])*100
        wide['CREDIT_'+y]=(wide['CORP_'+y]-wide['GOV_'+y])*100
    return wide


def check_bs(rs):
    if rs.error_code!='0':
        raise RuntimeError(rs.error_msg)
    # Old BaoStock get_data uses DataFrame.append across pages.
    rows=[]
    while rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code!='0':
        raise RuntimeError(rs.error_msg)
    return pd.DataFrame.from_records(rows,columns=rs.fields)


def alarm(*_):
    raise TimeoutError('请求超时')


def bundled_calendar():
    from akshare.futures.cons import get_calendar
    return pd.DataFrame({'date':get_calendar()})


def calendar_days(frame,start,end):
    if frame is None or 'date' not in frame:
        raise ValueError('无日期字段')
    days=sorted(set(dates(frame['date']).dropna()))
    days=[d for d in days if start<=d<=end]
    if not days:
        raise ValueError('指定期间无交易日')
    stamps=[dt.date.fromisoformat(d) for d in days]
    if any(d.weekday()>=5 for d in stamps):
        raise ValueError('交易日历含周末')
    if any((b-a).days>14 for a,b in zip(stamps,stamps[1:])):
        raise ValueError('交易日历内部存在超过14天的缺口')
    return days


class Job:
    def __init__(self,args,ak,bs):
        self.a,self.ak,self.bs=args,ak,bs
        self.root=ROOT/'runs'/args.start
        self.root.mkdir(parents=True,exist_ok=True)
        self.lock=(self.root/'.lock').open('a')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.events=(self.root/'events.jsonl').open('a',encoding='utf8')
        self.failures=[]
        self.count=0
        self.summary=[]
        self.online=False
        self.streak={}
        self.repair=getattr(args,'repair',False)
        self.skipped=[]
        self.raw=self.root/'raw'
        scope='' if len(args.market)==3 else '_'+ '_'.join(args.market)
        self.dest=self.root/('snapshot_'+args.end+scope+('_repair' if self.repair else ''))
        self.dest.mkdir(exist_ok=True)
        print('目录',self.dest,'日期',args.start,args.end,flush=True)

    def query(self,method,**kw):
        if not self.online:
            login=self.bs.login()
            if login.error_code!='0':
                raise RuntimeError(login.error_msg)
            self.online=True
        return check_bs(getattr(self.bs,method)(**kw))

    def task(self,key,fetch,required=('date',),unique=None):
        path=self.raw/(key+'.csv')
        group=key.rsplit('/',1)[0]
        cache_only=self.repair and group in ('contracts/DCE','corp_history','corp')
        if cache_only and not path.exists():
            self.skipped.append((key,'补采模式仅复用缓存'))
            return None
        if self.streak.get(group,0)>=self.a.stop_after and not path.exists():
            self.skipped.append((key,'同源连续失败，未请求'))
            return None
        error=''
        self.count+=1
        attempts=1 if cache_only else self.a.retries+1
        for attempt in range(attempts):
            cached=path.exists() and not self.a.refresh and not attempt
            try:
                if cached:
                    df=pd.read_csv(path,dtype={'date':str,'code':str})
                else:
                    time.sleep(self.a.pause)
                    signal.alarm(self.a.timeout)
                    try:
                        df=fetch()
                    finally:
                        signal.alarm(0)
                if df.empty or not set(required).issubset(df.columns) or df[list(required)].isna().any().any():
                    raise ValueError('空响应或必要字段缺失')
                if unique and df.duplicated(unique).any():
                    raise ValueError('重复主键')
                if not cached:
                    write(df,path)
                state='缓存' if cached else '成功'
                break
            except Exception as exc:
                error=f'{type(exc).__name__} {exc}'[:350]
                self.online=False
                if attempt+1<attempts:
                    print('重试',key,error,flush=True)
                    time.sleep(2**attempt)
        else:
            state='失败'
            self.streak[group]=self.streak.get(group,0)+1
            if self.streak[group]==self.a.stop_after:
                print(group,'连续失败，跳过其余未缓存请求，详见 skipped.csv')
            self.failures.append(dict(task=key,error=error))
            df=None
            write(pd.DataFrame(self.failures),self.dest/'failed.csv')
        if state=='成功':
            self.streak[group]=0
        event=dict(time=dt.datetime.now(dt.timezone.utc).isoformat(),task=key,state=state,
                   rows=0 if df is None else len(df),error=error if df is None else '')
        self.events.write(json.dumps(event,ensure_ascii=False)+'\n')
        self.events.flush()
        if state!='缓存' or self.count%100==0:
            print(f'[{self.count}] {state} {key} {event["rows"]}行 累计失败{len(self.failures)}',event['error'],flush=True)
        return df

    def record(self,market,node,observed,expected=None,note=''):
        values=sorted(set(observed))
        missing=sorted(set(expected)-set(values)) if expected is not None else []
        state='无数据' if not values else ('有缺口' if missing else '有记录')
        self.summary.append(dict(market=market,node=node,status=state,rows=len(values),
                            first=values[0] if values else '',last=values[-1] if values else '',
                            missing=len(missing) if expected is not None else '',note=note))
        if missing:
            self.gaps.extend((market,node,d) for d in missing)
        if market!='stock' or not values:
            print(market,node,state,len(values),values[:1],values[-1:],'缺口',len(missing),note)

    def calendar(self):
        start,end=self.a.start,self.a.end
        def bao():
            d=self.query('query_trade_dates',start_date=start,end_date=end)
            valid=d.is_trading_day.astype(str).str.strip().isin(['1','1.0','True'])
            return d.loc[valid,['calendar_date']].rename(columns={'calendar_date':'date'})
        def sina():
            return self.ak.tool_trade_date_hist_sina().rename(columns={'trade_date':'date'})
        errors=[]
        options=[]
        for name,fetch in [('AKShare 内置',bundled_calendar),('BaoStock',bao),('新浪',sina)]:
            try:
                if name=='AKShare 内置':
                    frame=fetch()
                else:
                    key='calendar/'+('sina_' if name=='新浪' else '')+end
                    def download():
                        return pd.DataFrame({'date':calendar_days(fetch(),start,end)})
                    frame=self.task(key,download,unique=['date'])
                    if frame is None:
                        errors.append(name+' '+self.failures[-1]['error'])
                        continue
                days=calendar_days(frame,start,end)
                def gap(a,b):
                    return (dt.date.fromisoformat(b)-dt.date.fromisoformat(a)).days
                left,right=gap(start,days[0]),gap(days[-1],end)
                options.append((left+right,name,days))
                if left<=12 and right<=12:
                    break
                print('日历覆盖不足，尝试备用源',name,days[0],days[-1],flush=True)
            except Exception as exc:
                errors.append(f'{name} {type(exc).__name__} {exc}')
                print('日历源不可用',errors[-1],flush=True)
        if not options:
            raise RuntimeError('交易日历不可用：'+'；'.join(errors))
        _,source,self.days=min(options,key=lambda row:row[0])
        for a,b in [(start,self.days[0]),(self.days[-1],end)]:
            if gap(a,b)>12:
                error=f'日历不完整 {a} 至 {b}，仅采集已确认交易日'
                print(error,flush=True)
                self.failures.append(dict(task='calendar/range',error=error))
        write(pd.DataFrame(dict(date=self.days,source=source)),self.dest/'calendar.csv')
        print('参考交易日',source,len(self.days),self.days[0],self.days[-1],flush=True)

    def stock(self):
        chunks=[]
        for day in reversed(self.days):
            def members():
                d=self.query('query_zz500_stocks',date=day)
                if not 480<=len(d)<=520 or not d.code.str.match(r'^(sh|sz)\.\d{6}$').all():
                    raise ValueError(f'中证500成分数量或代码异常 {len(d)}')
                if 'updateDate' in d and (dates(d.updateDate)>day).any():
                    raise ValueError('成分生效日晚于查询日')
                return d.assign(date=day)
            d=self.task('members/'+day,members,('date','code'),['date','code'])
            if d is not None:
                chunks.append(d)
        if not chunks:
            self.record('stock','CSI500',[],self.days)
            return
        m=pd.concat(chunks,ignore_index=True).sort_values(['date','code'])
        write(m,self.dest/'members.csv')
        self.record('membership','CSI500',m.date,self.days)
        print('历史成分证券并集',m.code.nunique())
        for code,g in m.groupby('code'):
            lo,hi=g.date.min(),g.date.max()
            def prices():
                d=self.query('query_history_k_data_plus',code=code,
                    fields='date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,adjustflag',
                    start_date=lo,end_date=hi,frequency='d',adjustflag='1')
                if not d.code.eq(code).all() or not d.date.between(lo,hi).all():
                    raise ValueError('日期或证券错配')
                return d[number(d.close)>0]
            d=self.task(f'stock/{code}_{lo}_{hi}',prices,('date','code','close'),['date'])
            active=[] if d is None else d.loc[number(d.tradestatus)==1,'date']
            self.record('stock',code,set(active)&set(g.date),g.date,'缺口含停牌')

    def sina_proxy(self,symbol,days):
        def fetch():
            frame=self.ak.futures_zh_daily_sina(symbol=symbol+'0').copy()
            frame['date']=dates(frame.date)
            frame['close']=number(frame.close)
            frame=frame[frame.date.between(self.a.start,self.a.end) & (frame.close>0)]
            return frame.sort_values('date').assign(source='sina',symbol=symbol+'0')
        df=self.task(f'sina_continuous/{symbol}0_{self.a.end}',fetch,
                     ('date','close','symbol','source'),['date'])
        observed=[] if df is None else df.date.tolist()
        start=min(observed) if observed else self.a.start
        self.record('future_proxy',symbol,observed,[d for d in days if d>=start],
                    '新浪连续行情，换月未核验，仅供补充')

    def futures(self):
        for venue,products in VENUES.items():
            first={'INE':'2018-03-26','CZCE':'2010-08-25'}.get(venue,self.a.start)
            days=[d for d in self.days if d>=first]
            chunks=[]
            for day in reversed(days):
                def fetch():
                    date=day.replace('-','')
                    direct=getattr(self.ak,'futures_daily_'+venue.lower(),None)
                    if direct:
                        data=direct(date=date)
                    else:
                        fn=getattr(self.ak,'futures_daily',None) or self.ak.get_futures_daily
                        data=fn(start_date=date,end_date=date,market=venue)
                    return futures_frame(data,venue,day)
                data=self.task(f'contracts/{venue}/{day}',fetch,('date','product','delivery'),['product','delivery'])
                if data is not None:
                    chunks.append(data)
            table=pd.concat(chunks,ignore_index=True) if chunks else pd.DataFrame(columns=['product'])
            for symbol in products.split():
                if self.repair and venue=='DCE':
                    self.sina_proxy(symbol,days)
                g=table[table['product']==symbol]
                if g.empty:
                    self.record('future',symbol,[],days,venue)
                    continue
                series=chain(g,self.days)
                write(series,self.dest/'continuous'/f'{symbol}.csv')
                good=series.loc[series.daily_return.notna(),'date']
                start=series.date.min()
                self.record('future',symbol,good,[d for d in days if d>start],
                            f'{venue} 首报价{start} 换月{int(series["roll"].sum())}次')
            self.flush()

    def bond(self):
        chunks=[]
        end=dt.date.fromisoformat(self.a.end)
        start=dt.date.fromisoformat(self.a.start)
        while end>=start:
            lo=max(start,end-dt.timedelta(days=179))
            a,b=lo.strftime('%Y%m%d'),end.strftime('%Y%m%d')
            def get_curve():
                d=curves(self.ak.bond_china_yield(start_date=a,end_date=b))
                return d[d.date.between(str(lo),str(end))]
            d=self.task(f'curves/{a}_{b}',get_curve,('date','node','value'),['date','node'])
            if d is not None:
                chunks.append(d)
            end=lo-dt.timedelta(days=1)
        for term in WEALTH:
            def get_wealth():
                d=self.ak.bond_treasury_index_cbond(indicator='财富',period=term)
                return pd.DataFrame(dict(date=dates(d.date),value=number(d.value),node='WEALTH_'+term)).dropna()
            d=self.task('wealth/'+term+'_'+self.a.end,get_wealth,('date','node','value'),['date','node'])
            if d is not None:
                chunks.append(d)
        def get_names():
            df=self.ak.bond_zh_close_yield_map_cm()
            names=df.cnLabel.astype(str)
            write(df,self.dest/'chinamoney_catalog.csv')
            # Never silently substitute bank, MTN or local government bonds.
            match=names.str.replace(r'\s+','',regex=True).str.fullmatch(r'企业债[（(]AAA[）)]')
            if not match.any():
                raise ValueError('未找到企业债(AAA)，请核查曲线目录或补录')
            return df.loc[match,['cnLabel']]
        catalog=self.task('corp/catalog_'+self.a.end,get_names,('cnLabel',))
        if catalog is not None:
            cutoff=(pd.Timestamp.now(tz='Asia/Shanghai')-pd.DateOffset(months=3)).strftime('%Y-%m-%d')
            print('中国货币网仅查近3个月，早于',cutoff,'的企业债请检查缺口')
            for month in reversed(sorted({d[:7] for d in self.days if d>=cutoff})):
                lo=max(self.a.start,month+'-01',cutoff)
                hi=min(self.a.end,(pd.Timestamp(month+'-01')+pd.offsets.MonthEnd()).strftime('%Y-%m-%d'))
                a,b=lo.replace('-',''),hi.replace('-','')
                def get_corp():
                    df=self.ak.bond_zh_close_yield_cm(symbol=catalog.cnLabel.iloc[0],period='1',start_date=a,end_date=b)
                    d=corporate(df)
                    return d[d.date.between(lo,hi)]
                d=self.task(f'corp/{a}_{b}',get_corp,('date','node','value'),['date','node'])
                if d is not None:
                    chunks.append(d)
        else:
            print('AAA企业债自动接口未确认，相关5条曲线及3条利差需检查。')
        # Only use an EXACT date match. The public page may ignore historical dates.
        known={d for chunk in chunks for d in chunk.loc[chunk.node.str.startswith('CORP_'),'date']}
        for day in reversed(self.days):
            if day not in known:
                hist=self.task('corp_history/'+day,lambda:enterprise(day),('date','node','value'),['date','node'])
                if hist is not None:
                    chunks.append(hist)
        table=pd.concat(chunks,ignore_index=True) if chunks else pd.DataFrame(columns=['date','node','value'])
        wide=table.pivot(index='date',columns='node',values='value').sort_index()
        wide=wide.loc[self.a.start:self.a.end].reindex(columns=BONDS)
        manual=self.root/'supplement_bonds.csv'
        if manual.exists():
            src=pd.read_csv(manual)
            if not set(src.node)<=set(BONDS[:-6]) or src.source.isna().any():
                raise ValueError('补录文件需要原始节点名、来源')
            src['date']=dates(src.date)
            src['value']=number(src.value)
            extra=src.pivot(index='date',columns='node',values='value').sort_index().loc[self.a.start:self.a.end]
            wide=wide.combine_first(extra).reindex(columns=BONDS)
        wide=spreads(wide)
        write(wide.reset_index(),self.dest/'bonds.csv')
        for node in BONDS:
            actual=wide[node].dropna().index
            self.record('bond',node,actual,self.days,'与A股日历的差异含市场休市差异')

    def flush(self):
        write(pd.DataFrame(self.skipped,columns=['task','reason']),self.dest/'skipped.csv')
        write(pd.DataFrame(self.summary,columns='market node status rows first last missing note'.split()),self.dest/'coverage.csv')
        write(pd.DataFrame(self.gaps,columns=['market','node','date']),self.dest/'gaps.csv')
        write(pd.DataFrame(self.failures,columns=['task','error']),self.dest/'failed.csv')

    def run(self):
        self.gaps=[]
        config=dict(vars(self.a),versions={n:importlib.metadata.version(n) for n in ['akshare','baostock','numpy','pandas']},
                    venues=VENUES,bonds=BONDS)
        (self.dest/'request.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
        try:
            self.calendar()
        except Exception:
            self.flush()
            raise
        order=sorted(self.a.market,key=['stock','futures','bond'].index) if self.repair else self.a.market
        for part in order:
            print('=== 开始',part,'===')
            try:
                getattr(self,part)()
            except Exception as exc:
                traceback.print_exc()
                self.failures.append(dict(task=part,error=str(exc)[:350]))
            self.flush()
        for market in ['membership','stock','future','future_proxy','bond']:
            records=[r for r in self.summary if r['market']==market]
            if records:
                print(market,'有记录',sum(r['rows']>0 for r in records),'/',len(records),
                      '存在缺口',sum(r['status']=='有缺口' for r in records))
        print('采集结束，失败任务',len(self.failures),'未请求',len(self.skipped),'报告目录',self.dest)
        status='需补充' if self.failures or self.skipped or any(r['rows']==0 or r['missing'] for r in self.summary) else '完成'
        print('状态',status,'缺口含休市、停牌及上市前后差异，详见 gaps.csv')
        return int(status!='完成')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',default='2007-01-31')
    parser.add_argument('--end',default=str(dt.datetime.now(ZoneInfo('Asia/Shanghai')).date()-dt.timedelta(days=1)))
    parser.add_argument('--market',nargs='+',choices=['stock','bond','futures'],default=['bond','futures','stock'])
    parser.add_argument('--pause',type=float,default=.35)
    parser.add_argument('--timeout',type=int,default=75)
    parser.add_argument('--retries',type=int,default=2)
    parser.add_argument('--stop-after',type=int,default=15)
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--repair',action='store_true',help='复用缓存，跳过大商所和企业债在线请求，另取新浪连续行情')
    args=parser.parse_args()
    if args.repair and args.refresh:
        parser.error('--repair 与 --refresh 不能同时使用')
    if dt.date.fromisoformat(args.start)>dt.date.fromisoformat(args.end) or args.stop_after<1 or args.timeout<1 or args.retries<0 or args.pause<0:
        parser.error('无效时间范围或重试参数')
    import akshare as ak
    import baostock as bs
    signal.signal(signal.SIGALRM,alarm)
    return Job(args,ak,bs).run()


if __name__=='__main__':
    raise SystemExit(main())
