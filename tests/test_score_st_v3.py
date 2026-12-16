"""Small CPU-only simulated panel. No financial data or production checkpoints."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

from tools.score_st_v3 import daily_stats, score, v3
from st_v2.test_pipeline import Fixture


class ReplayTests(unittest.TestCase):
    def test_correlation(self):
        a = np.array([[1,1,2,99],[2,1,0,99],[0,0,0,0],[0,1,2,3]],float)
        b = np.array([[1,2,3,0],[1,2,3,0],[1,2,3,0],[0,1,2,3]],float)
        mask = np.ones_like(a,bool)
        mask[:,-1] = False
        mask[-1,1:] = False
        stats,daily = daily_stats(a,b,mask,np.arange(4))
        self.assertEqual(stats['IC_days'],2)
        self.assertAlmostEqual(daily.RankIC.iloc[0],np.sqrt(.75))
        self.assertAlmostEqual(daily.IC.iloc[1],-1.)
        self.assertTrue(daily.IC.iloc[2:].isna().all())
        self.assertAlmostEqual(stats['ICIR'],stats['IC']/np.std([np.sqrt(.75),-1],ddof=1))

    def test_suite(self):
        torch.set_num_threads(2)
        data = Fixture()
        data.panel.targets = ['a','b','c']
        args = SimpleNamespace(device='cpu',batch=4,window=60,seed_count=1,
                               suite=True,epochs=1,test=True)
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            run,out = Path(tmp)/'run',Path(tmp)/'scores'
            v3.run(data,args,run)
            score(run,data,'cpu',out)
            df = pd.read_csv(out/'metrics.csv')
            self.assertEqual(len(df),4*len(v3.NAMES)-3)
            self.assertTrue(df[df.model=='Zero'].IC.isna().all())
            self.assertEqual(df[df.model=='only5'].horizon.tolist(),[5])
            self.assertTrue((out/'complete.json').exists())
            p = pd.read_csv(out/'seed42/full/predictions.csv.gz')
            self.assertEqual(len(p),47)
            self.assertAlmostEqual((p.prediction-p.actual).abs()[p.horizon==5].mean(),
                                   v3.read(run/'seed42/full/test.json')['primary'])
            data.x[-1,0,0] += 1
            with self.assertRaisesRegex(ValueError,'TEST 数据'):
                score(run,data,'cpu',out)

    def test_paired_seeds_and_tamper(self):
        torch.set_num_threads(2)
        data = Fixture()
        data.panel.targets = ['a','b','c']
        args = SimpleNamespace(device='cpu',batch=4,window=60,seed_count=2,
                               suite=False,epochs=1,test=True)
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            run,out = Path(tmp)/'run',Path(tmp)/'scores'
            v3.run(data,args,run)
            score(run,data,'cpu',out)
            df = pd.read_csv(out/'summary.csv')
            zero = df[(df.model=='Zero') & (df.horizon==5)].iloc[0]
            gains = [v3.percentage(v3.read(run/f'seed{s}/Zero/test.json')['primary'],
                                   v3.read(run/f'seed{s}/full/test.json')['primary']) for s in (42,43)]
            self.assertAlmostEqual(zero.Full_MAE_gain_pct,np.mean(gains))
            self.assertAlmostEqual(zero.Full_MAE_gain_pct_sd,np.std(gains,ddof=1))
            (run/'seed42/full/best.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'检查点'):
                score(run,data,'cpu',out)
