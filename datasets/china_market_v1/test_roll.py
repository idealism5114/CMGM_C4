import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import roll


class TestRoll(unittest.TestCase):
    def test_unique(self):
        self.assertEqual(roll.identify((100,200,40),{1:(200,400,99)})[0],1)
        self.assertEqual(roll.identify((100,200,40),{1:(100,200,40),2:(100,200,41)})[1],'ambiguous')
        self.assertIsNone(roll.identify((0,0,40),{1:(0,0,40)})[0])

    def test_windows(self):
        rows = [(i,100 if i<5 else 125,1 if i<5 else 2,'1',100 if i<5 else 125,
                 100 if i<5 else 125) for i in range(11)]
        d = roll.compare(rows)
        self.assertEqual(d.evidence[5],'raw_splice')
        self.assertEqual(roll.stats(d)['roll5_n'],5)
        self.assertAlmostEqual(roll.stats(d)['roll5_bp'],2500)
        self.assertAlmostEqual(roll.stats(d)['normal5_bp'],0)
        adjusted = roll.compare([(i,100,k,s,p,b) for i,_,k,s,p,b in rows])
        self.assertEqual(adjusted.evidence[5],'same_contract')
        self.assertAlmostEqual(roll.stats(adjusted)['roll5_bp'],0)
        rows[4]=(4,100,None,'ambiguous',None,None)
        self.assertEqual(roll.stats(roll.compare(rows))['roll5_n'],0)
        self.assertTrue(roll.compare(rows).diff5_bp.iloc[:5].isna().all())
        self.assertEqual(roll.stats(roll.compare([(i,100,None,'unmatched',None,None) for i in range(10)]))['matched'],0)

    def test_server_flow(self):
        days = pd.bdate_range('2015-02-02',periods=12).strftime('%Y-%m-%d')
        def api(symbol):
            self.assertEqual(symbol,'CU0')
            return pd.DataFrame(dict(date=days,close=[100]*5+[110]*7,hold=300,volume=100))
        with tempfile.TemporaryDirectory() as tmp, patch.object(roll,'VENUES',{'SHFE':'CU'}), patch.object(roll.time,'sleep'):
            root = Path(tmp)
            roll.write(pd.DataFrame(dict(date=days)),root/'snapshot_2026-12-20_repair/calendar.csv')
            for i,day in enumerate(days):
                table = pd.DataFrame(dict(date=day,product='CU',delivery=[201505,201509],
                                          volume=[100,50] if i<5 else [50,100],
                                          open_interest=300,close=[100,110]))
                roll.write(table,root/'raw/contracts/SHFE'/(day+'.csv'))
            for out,source in [(root/'first',api),(root/'cached',None)]:
                self.assertEqual(roll.run(root,out,source),0)
                self.assertEqual(pd.read_csv(out/'overall.csv').raw.iloc[0],1)
                self.assertEqual(pd.read_csv(out/'switches.csv').date.tolist(),[days[5]])
