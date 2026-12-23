import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import pandas as pd

import probe


class TestProbe(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range('2015-01-01','2015-05-08')
        self.frame = pd.DataFrame(dict(date=self.days,hold=123,settle=2200))

    def test_symbol(self):
        for s in probe.SAMPLE:
            self.assertEqual(probe.contract(s.lower()),s)
        for s in ('M0','M1513','CU1505','../M1505'):
            with self.assertRaises(argparse.ArgumentTypeError):
                probe.contract(s)

    def test_bad_data(self):
        def check(frame):
            return probe.inspect('M1505',frame,self.days)['status']
        self.assertEqual(check(self.frame),'初筛通过')
        self.assertEqual(check(self.frame.drop(index=5)),'需复核')
        self.assertEqual(check(pd.concat([self.frame,self.frame])),'需复核')
        self.assertEqual(check(self.frame.assign(hold=0)),'失败')
        self.assertEqual(check(self.frame.assign(settle=0)),'失败')
        self.assertEqual(check(self.frame.drop(columns='hold')),'失败')
        self.assertEqual(check(self.frame.assign(date='2025-06-01')),'失败')
        self.assertEqual(check(self.frame.assign(symbol='M0')),'失败')

    def test_retry_and_continue(self):
        complete = self.frame.assign(open=2200,high=2200,low=2200,close=2200,volume=10)
        api = Mock(side_effect=[TimeoutError(),complete,None,None,self.frame])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(probe.probe(api,['M1505','I1609','JD1805'],out,
                                         self.days,retries=1,pause=0),1)
            rows = pd.read_csv(out/'summary.csv')
            self.assertEqual(rows.attempts.tolist(),[2,2,1])
            self.assertEqual(rows.status.tolist(),['初筛通过','失败','失败'])
            self.assertTrue((out/'M1505.csv').is_file())

    def test_raw_diagnostics(self):
        for body in ('', '<html>', 'var x=(null);','[]','{}','not json'):
            with self.assertRaises(probe.ResponseError):
                probe.parse_payload(body)
        data = probe.parse_payload('var x=([{"d":"2015-01-02","p":1,"s":0},'
                                   '{"d":"2015-01-05","p":1},{"d":"2015-01-06","p":3,"s":23}]);')
        row = probe.inspect('M1505',data,self.days)
        self.assertEqual(row['zero_settle'],1)
        self.assertEqual(row['missing_settle'],1)
        self.assertEqual(row['bad_settle_positive_hold'],2)
        self.assertEqual(row['first_settle'],pd.Timestamp('2015-01-06'))
        missing = probe.parse_payload('[{"d":"2015-01-05","p":1}]')
        self.assertEqual(probe.inspect('M1505',missing,self.days)['reason'],'缺字段 settle')

    def test_diagnostic_continues(self):
        api = Mock(side_effect=[probe.ResponseError('接口返回null或空数组'),KeyError('settle'),self.frame])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            probe.probe(api,['I1609','JD1805','M1505'],out,self.days,pause=0)
            rows = pd.read_csv(out/'summary.csv')
            self.assertEqual(rows.attempts.tolist(),[1,1,1])
            self.assertIn('settle',rows.reason.iloc[1])
            self.assertEqual(rows.absent_fields.iloc[2],'open,high,low,close,volume')
