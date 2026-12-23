import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import audit as a
import fetch as f


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.days = pd.bdate_range('2020-01-01',periods=200).strftime('%Y-%m-%d').rename('date')

    def test_windows(self):
        ret = pd.DataFrame({'M':0.,'CU':0.},index=self.days)
        ret.iloc[80,0] = np.nan
        ok = a.windows(ret,self.days[100],self.days[150],self.root)
        self.assertEqual(ok.CU.sum(),200-59-15)
        self.assertFalse(ok.M.iloc[75:140].any())
        self.assertTrue(ok.CU.iloc[100])
        self.assertFalse(ok.CU.iloc[95:100].any())
        self.assertFalse(ok.CU.iloc[145:150].any())
        self.assertFalse(ok.CU.iloc[-5:].any())

    def test_contracts_and_proxy(self):
        days = self.days[:5]
        frames = []
        for i in [0,1,2,4]:
            day = days[i]
            frame = pd.DataFrame(dict(date=day,product='CU',delivery=[202005,202006],
                                      settle=[100+i,200+i],open_interest=[100 if i==0 else 10,50]))
            f.write(frame,self.root/'contracts/SHFE'/f'{day}.csv')
            frames.append(frame)
        chain = f.chain(pd.concat(frames),days)
        f.write(chain,self.root/'continuous/CU.csv')
        proxy = pd.DataFrame(dict(date=days[[0,1,3,4]],symbol='M0',source='sina',close=[10,12,14,15]))
        f.write(proxy,self.root/'sina_continuous'/f'M0_{days[-1]}.csv')
        ret = a.futures(self.root,self.root,days,days[-1],self.root)
        self.assertAlmostEqual(ret.CU.iloc[2],202/201-1)
        self.assertEqual(ret.M.count(),2)
        self.assertEqual(ret.CU.count(),2)
        self.assertEqual(pd.read_csv(self.root/'events.csv').roll.sum(),1)
        chain.loc[2,'prior_settle'] = 101
        ref = a.rebuild(self.root,'SHFE',days).drop(columns='product').set_index('date')
        self.assertAlmostEqual(ref.roll_gap.iloc[2],201/101-1)
        self.assertEqual(a.check_chain(chain.set_index('date'),ref).sum(),1)

    def test_membership_and_bonds(self):
        days = self.days[:5]
        code = 'sh.600001'
        f.write(pd.DataFrame(dict(date=days[[0,2,3,4]],code=code)),self.root/'members.csv')
        f.write(pd.DataFrame(dict(date=days[:4],code=code,close=10,tradestatus=[1,1,0,9])),
                self.root/'stock'/f'{code}_{days[0]}_{days[-1]}.csv')
        a.stocks(self.root,self.root,days,self.root)
        self.assertEqual(pd.read_csv(self.root/'stocks.csv').iloc[0,3:8].tolist(),[4,1,1,1,1])
        f.write(pd.DataFrame(dict(date=days,GOV_10Y=4,GOV_1Y=2,TERM_1Y=1)),self.root/'bonds.csv')
        a.bonds(self.root,days,self.root)
        b = pd.read_csv(self.root/'bonds.csv',index_col='node')
        self.assertEqual(b.loc['TERM_1Y','spread_errors'],5)
