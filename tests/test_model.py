import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from src.model import *
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=pd.read_csv(Path(__file__).parents[1]/'data/snapshot.csv',parse_dates=['Date']).set_index('Date')['Bitcoin Price']; cls.a=bottoms(cls.s); cls.c=fit(cls.a,DEFAULT)
    def test_anchors(self):
        self.assertEqual(len(combinations(self.a)),11)
        for k in DEFAULT:self.assertAlmostEqual(price(self.c,self.a[k][0]),self.a[k][1],places=6)
    def test_cycles(self):
        cs=bottom_cycles(self.s,self.a,self.c); self.assertEqual(cs[-1]['days'],1443)
        for c in cs:
            self.assertAlmostEqual(c['monthly'].iloc[0]/c['base'],1)
        self.assertAlmostEqual(cs[-1]['endprice'],price(self.c,cs[-1]['end']))
        self.assertAlmostEqual(cs[-1]['future'].iloc[-1],cs[-1]['endprice'])
    def test_no_hindsight(self):
        self.assertNotIn('2026',bottoms(self.s.loc[:'2022-12-31']))
    def test_halving(self):
        cs=halving_cycles(self.s,self.c)
        for a,b in zip(cs,cs[1:]):self.assertEqual(a['end'],b['start'])
        self.assertEqual(list(table(cs).columns),list(table(bottom_cycles(self.s,self.a,self.c)).columns))
    def test_model_switch(self):
        alt=fit(self.a,('2018','2022','2026'))
        for fn in [lambda c:bottom_cycles(self.s,self.a,c),lambda c:halving_cycles(self.s,c)]:self.assertNotEqual(fn(self.c)[-1]['endprice'],fn(alt)[-1]['endprice'])
if __name__=='__main__':unittest.main()
