import io
import contextlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import pandas as pd
import numpy as np
import fetch as f


class Tests(unittest.TestCase):
    def test_contracts(self):
        days=['2020-01-02','2020-01-03','2020-01-06','2020-01-07','2020-01-08']
        frames=[]
        for d,a,b,x,y in zip(days,[100,101,105,0,104],[200,202,204,0,205],
                             [100,10,10,0,1],[10,100,100,0,2]):
            if a:
                df=pd.DataFrame(dict(date=d,symbol=['TA005','TA009'],settle=[a,b],open_interest=[x,y]))
                frames.append(f.futures_frame(df,'CZCE',d))
        series=f.chain(pd.concat(frames),days)
        self.assertEqual(series.contract.iloc[1],202005)
        self.assertEqual(series.contract.iloc[2],202009)
        self.assertEqual(series.roll.sum(),1)
        self.assertAlmostEqual(series.daily_return.iloc[2],204/202-1)
        self.assertTrue(np.isnan(series.daily_return.iloc[-1]))
        self.assertNotEqual(series.segment.iloc[2],series.segment.iloc[-1])

    def test_curves(self):
        wide=f.spreads(pd.DataFrame({'GOV_10Y':[3,2],'GOV_1Y':[2,1],'CORP_1Y':[4,np.nan]}))
        self.assertEqual(wide.CREDIT_1Y.iloc[0],200)
        self.assertTrue(pd.isna(wide.CREDIT_1Y.iloc[1]))
        self.assertEqual(wide.TERM_1Y.iloc[0],100)
        self.assertEqual(len(wide.columns),36)
        self.assertEqual(len(f.MARKETS),47)

    def test_dated(self):
        html='<table><tr><th>曲线名称</th>'+''.join('<th>'+t.replace('Y','年')+'</th>' for t in f.CURVES['CORP'])+'</tr><tr><td>企业债AAA(%)</td>'+'<td>3</td>'*5+'</tr></table>数据时间:2020年1月2日'
        with self.assertRaises(ValueError):
            f.parse_enterprise(html,'2020-01-03')
        self.assertEqual(len(f.parse_enterprise(html,'2020-01-02')),5)

    def test_calendar_sources(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            j=f.Job.__new__(f.Job)
            j.dest=Path(tmp)
            j.a=SimpleNamespace(start='2020-01-01',end='2020-01-06')
            j.failures=[]
            j.task=lambda *a,**kw: self.fail('unexpected online request')
            local=pd.DataFrame({'date':['20200102','20200103','20200106']})
            with patch.object(f,'bundled_calendar',return_value=local):
                j.calendar()
                self.assertEqual(j.days,['2020-01-02','2020-01-03','2020-01-06'])
            j.task=lambda *a,**kw: local
            with patch.object(f,'bundled_calendar',side_effect=ImportError()):
                j.calendar()
                self.assertEqual(pd.read_csv(j.dest/'calendar.csv').source.iloc[0],'BaoStock')
            j.a.end='2020-02-06'
            with patch.object(f,'bundled_calendar',return_value=local):
                j.calendar()
                self.assertEqual(j.failures[-1]['task'],'calendar/range')
            with self.assertRaises(ValueError):
                f.calendar_days(pd.DataFrame({'date':['20200104']}),j.a.start,j.a.end)

    @patch.object(f,'bundled_calendar',side_effect=ImportError())
    def test_collect(self,_calendar):
        def result(frame):
            if frame is None:
                return SimpleNamespace(error_code='0')
            rows=frame.values.tolist()[::-1]
            return SimpleNamespace(error_code='0',fields=frame.columns,
                                   next=lambda: bool(rows),get_row_data=rows.pop)
        day='2020-01-02'
        bs=SimpleNamespace(login=lambda:result(None),query_trade_dates=lambda **kw:
            result(pd.DataFrame(dict(calendar_date=[day],is_trading_day=['1']))),
            query_zz500_stocks=lambda **kw:result(pd.DataFrame(dict(code=[f'sh.{i:06d}' for i in range(500)],updateDate=day))),
            query_history_k_data_plus=lambda **kw:result(pd.DataFrame(dict(date=[day],code=kw['code'],close='1',tradestatus='1'))))
        def futures(start_date,end_date,market):
            symbols=[s+'2005' for s in f.VENUES[market].split()]
            return pd.DataFrame(dict(date=start_date,symbol=symbols,open_interest=2,settle=100))
        names=['中债国债收益率曲线','中债商业银行普通债收益率曲线(AAA)','中债中短期票据收益率曲线(AAA)']
        ak=SimpleNamespace(futures_daily=futures,bond_china_yield=lambda **kw:pd.DataFrame(
            dict(日期=day,曲线名称=names,**{s.replace('Y','年').replace('M','月'):1 for s in f.TERMS})),
            bond_treasury_index_cbond=lambda **kw:pd.DataFrame(dict(date=[day],value=[100])),
            bond_zh_close_yield_map_cm=lambda:pd.DataFrame(dict(cnLabel=['其他债'])))
        with tempfile.TemporaryDirectory() as tmp,patch.object(f,'ROOT',Path(tmp)),contextlib.redirect_stdout(io.StringIO()):
            args=SimpleNamespace(start=day,end=day,market=['bond','futures','stock'],pause=0,timeout=20,
                                 retries=0,refresh=False,stop_after=15)
            with patch.object(f.importlib.metadata,'version',return_value='mock'), patch.object(f,'enterprise',side_effect=ValueError('unavailable')):
                j=f.Job(args,ak,bs)
                try:
                    self.assertEqual(j.run(),1)
                    report=pd.read_csv(j.dest/'coverage.csv')
                    self.assertEqual(len(report),584)
                    self.assertEqual(len(report.query('market=="bond" and rows==1')),28)
                    self.assertEqual(len(report.query('market=="stock" and rows==1')),500)
                    self.assertEqual(len(j.failures),2)
                    self.assertEqual(len(j.task('members/'+day,lambda:None)),500)
                finally:
                    j.lock.close()
                    j.events.close()

    def test_pages(self):
        rows=iter([[str(i)] for i in range(3000)])
        rs=SimpleNamespace(error_code='0',fields=['x'])
        def advance():
            rs.row=next(rows,None)
            return rs.row is not None
        rs.next=advance
        rs.get_row_data=lambda:rs.row
        self.assertEqual(f.check_bs(rs).x.tolist(),list(map(str,range(3000))))
        def failed():
            rs.error_code='1'
            rs.error_msg='failed page'
            return False
        rs.next=failed
        with self.assertRaisesRegex(RuntimeError,'failed page'):
            f.check_bs(rs)

    def test_repair(self):
        day='2020-01-02'
        args=SimpleNamespace(start=day,end=day,market=['futures'],pause=0,timeout=20,
                             retries=0,refresh=False,stop_after=15,repair=True)
        calls=[]
        def sina(symbol):
            calls.append(symbol)
            return pd.DataFrame(dict(date=[day,'2020-01-03'],close=[100,101]))
        with tempfile.TemporaryDirectory() as tmp,patch.object(f,'ROOT',Path(tmp)),contextlib.redirect_stdout(io.StringIO()):
            j=f.Job(args,SimpleNamespace(futures_zh_daily_sina=sina),None)
            try:
                j.days=[day]
                j.gaps=[]
                with patch.object(f,'VENUES',{'DCE':'I M'}):
                    j.futures()
                    j.futures()
                j.task('corp_history/'+day,lambda:self.fail('unexpected request'))
                j.flush()
                self.assertEqual(calls,['I0','M0'])
                self.assertEqual(len(j.skipped),3)
                self.assertFalse(j.failures)
                self.assertFalse((j.dest/'continuous').exists())
                self.assertEqual([r['rows'] for r in j.summary],[1,0,1,0]*2)
            finally:
                j.lock.close()
                j.events.close()
