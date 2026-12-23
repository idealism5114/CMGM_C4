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
        api = Mock(side_effect=[TimeoutError(),self.frame,None,None,self.frame])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(probe.probe(api,['M1505','I1609','JD1805'],out,
                                         self.days,retries=1,pause=0),1)
            rows = pd.read_csv(out/'summary.csv')
            self.assertEqual(rows.attempts.tolist(),[2,2,1])
            self.assertEqual(rows.status.tolist(),['初筛通过','失败','失败'])
            self.assertTrue((out/'M1505.csv').is_file())
