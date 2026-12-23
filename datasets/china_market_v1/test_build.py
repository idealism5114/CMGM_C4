import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import build as b
from fetch import write
from st_v4.model import STV4


class TestBuild(unittest.TestCase):
    def test_boundaries(self):
        returns = np.full((130,2),0.01)
        split = np.array(['TRAIN']*80+['VAL']*50)
        returns[70,1] = np.nan
        y,m = b.labels(returns,split)
        self.assertAlmostEqual(y[59,0,1],1.01**5-1)
        self.assertFalse(m[:59].any())
        self.assertFalse(m[75:80,:,1].any())
        self.assertTrue(m[80,0,1])
        self.assertFalse(m[65:,1,1].any())
        self.assertFalse(m[-5:,:,1].any())

    def test_panel(self):
        torch.set_num_threads(1)
        days = pd.DatetimeIndex([])
        for year,n in [(2014,85),(2015,85),(2023,35),(2025,35)]:
            days = days.append(pd.bdate_range(f'{year}-01-02',periods=n))
        days = days.append(pd.DatetimeIndex(['2026-12-18'])).strftime('%Y-%m-%d').rename('date')
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            snap,raw,out = base/'snapshot',base/'raw',base/'panel'
            out.mkdir()
            write(pd.DataFrame(dict(date=days)),snap/'calendar.csv')
            idx = np.arange(len(days))
            bonds = pd.DataFrame({k:2+idx*.001+i*.01 for i,k in enumerate(b.BOND_IDS)},index=days)
            write(b.spreads(bonds).reset_index(),snap/'bonds.csv')
            stock = pd.DataFrame(dict(date=days,code='sh.600001',adjustflag=1,close=100+idx,
                                      tradestatus=1,amount=500,volume=500,turn=1))
            stock.loc[100,'tradestatus'] = 0
            write(stock,raw/'stock'/f'sh.600001_{days[0]}_{days[-1]}.csv')
            members = {'sh.600001':days.delete(110)}
            for venue,group in b.VENUES.items():
                if venue=='DCE':
                    continue
                products = group.split()
                for i,day in enumerate(days):
                    px = 100+i*.2
                    data = pd.DataFrame(dict(date=day,product=np.repeat(products,3),
                        delivery=[202701,202702,202703]*len(products),
                        settle=[px,px+10,px+20]*len(products),close=px,high=px+1,low=px-1,
                        open_interest=([200,100,50] if i<90 else [100,200,50])*len(products),volume=100))
                    write(data,raw/'contracts'/venue/(day+'.csv'))
                ref = b.rebuild(raw,venue,days)
                for sym,g in ref.groupby('product'):
                    write(g.assign(segment=[1]*len(g)),snap/'continuous'/f'{sym}.csv')
            with patch.object(b,'membership',return_value=members):
                b.build(snap,out)
            b.verify(out)
            data = b.ChinaData(out)
            self.assertEqual(data.shape['targets'],29)
            self.assertFalse(data.x[[100,110],0].any())
            self.assertFalse(data.x[91,-1,28+14])
            self.assertTrue(data.x[91,-1,28+26])
            self.assertFalse(data.x[0,1].any())
            self.assertAlmostEqual(np.load(out/'daily_returns.npy')[91,0],.2/(110+90*.2))
            with self.assertRaises(ValueError):
                data.split('test')
            x,y,m = next(data.batches('train',60,1))
            model = STV4(data.shape)
            pred = model(x)
            self.assertEqual(pred.shape,y[:,1].shape)
            (pred-y[:,1]).abs()[m[:,1]].mean().backward()
            self.assertTrue(torch.isfinite(model.ids.grad).all())

    def test_membership_and_lag(self):
        days = pd.bdate_range('2015-01-05',periods=5).strftime('%Y-%m-%d').rename('date')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            codes = [f'sh.{i:06d}' for i in range(500)]
            members = pd.DataFrame(dict(date=np.repeat(days,500),code=codes*5))
            members.loc[0,'code'] = 'sz.000999'
            write(members,root/'members.csv')
            groups = b.membership(root,days,days)
            self.assertEqual(len(groups),501)
            self.assertNotIn(days[0],groups[codes[0]])
            bonds = pd.DataFrame({k:np.arange(5)+i for i,k in enumerate(b.BOND_IDS)},index=days)
            write(b.spreads(bonds).reset_index(),root/'bonds.csv')
            shifted = b.bond_frames(root,days)
            self.assertTrue(np.isnan(shifted['GOV_1Y'].value.iloc[0]))
            self.assertEqual(shifted['GOV_1Y'].value.iloc[2],bonds.GOV_1Y.iloc[1])
            self.assertEqual(shifted['TERM_1Y'].value.iloc[2],bonds.GOV_10Y.iloc[1]-bonds.GOV_1Y.iloc[1])

    def test_train_only_scaling(self):
        days = pd.bdate_range('2014-10-01',periods=120).strftime('%Y-%m-%d').rename('date')
        split = np.array(['TRAIN']*80+['VAL']*40)
        assets = [dict(asset_id='X',market='stock',economic_type=b.KINDS[0])]
        with tempfile.TemporaryDirectory() as tmp:
            for n in [1,2]:
                out = Path(tmp)/str(n)
                out.mkdir()
                df = pd.DataFrame(dict(value=np.arange(120)+100.,volume=30.),index=days)
                df.loc[days[80:],'value'] *= n
                b.features(out,assets,days,split,lambda a:df)
            a,c = Path(tmp)/'1',Path(tmp)/'2'
            self.assertEqual(b.read(a/'scaler.json'),b.read(c/'scaler.json'))
            np.testing.assert_array_equal(np.load(a/'features.npy')[:80],np.load(c/'features.npy')[:80])
