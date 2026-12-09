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
    def test_dynamic_anchor(self):
        s=self.s.copy(); s.loc[pd.Timestamp('2026-12-04')]=42000; s.loc[pd.Timestamp('2026-12-05')]=41000
        self.assertEqual(bottoms(s)['2026'],(pd.Timestamp('2026-12-05'),41000))
        self.assertEqual(bottoms(s.loc[:'2026-12-04'])['2026'][1],42000)
    def test_backtest(self):
        a=dict(self.a); a['2026']=(pd.Timestamp('2026-12-05'),41000.)
        target=pd.Timestamp('2030-11-22'); t,h=bottom_backtest(a,target)
        self.assertEqual(list(t.Fit),['2015 + 2018','2018 + 2022','2022 + 2026'])
        self.assertAlmostEqual(t.iloc[1]['Estimated bottom'],price(fit(a,('2018','2022')),a['2026'][0]))
        self.assertAlmostEqual(h,max(0,-t.iloc[0]['Actual vs estimate'],-t.iloc[1]['Actual vs estimate']))
        self.assertTrue(pd.isna(t.iloc[-1]['Observed bottom']))
    def test_auto_model(self):
        a=dict(self.a)
        a['2026']=(pd.Timestamp('2026-12-05'),41000.)
        models=combinations(a); target=projected_bottom_date(a)
        winner=conservative_model(models,target)
        self.assertEqual(winner,('2022','2026'))
        self.assertEqual(price(models[winner],target),min(price(c,target) for c in models.values()))
        older={k:v for k,v in a.items() if k!='2026'}
        self.assertNotIn('2026',conservative_model(combinations(older),projected_bottom_date(older)))
        self.assertNotEqual(winner,conservative_model(combinations(self.a),projected_bottom_date(self.a)))
    def test_adjusted_curve(self):
        a=dict(self.a); a['2026']=(pd.Timestamp('2026-12-05'),41000.)
        target=projected_bottom_date(a); r=adjusted_bottom_curve(a,target)
        self.assertIsNotNone(r)
        for d,p in a.values(): self.assertAlmostEqual(r['historical'].loc[d],p,places=5)
        self.assertAlmostEqual(r['future'].loc[target],r['adjusted'],places=5)
        self.assertAlmostEqual(r['adjusted'],r['baseline']*(1-r['haircut']))
        self.assertIsNone(adjusted_bottom_curve(dict(list(a.items())[:3]),target))
    def test_extended_adjusted_curve(self):
        a=dict(self.a); a['2026']=(pd.Timestamp('2026-12-05'),41000.)
        target=projected_bottom_date(a); r=adjusted_bottom_curve(a,target)
        points=list(a.values()); interval=target-points[-1][0]
        self.assertEqual(len(r['projections']),3)
        for i,p in enumerate(r['projections']):
            self.assertEqual(p['date'],target+i*interval)
            self.assertAlmostEqual(p['baseline'],price(fit({'a':points[-2],'b':points[-1]},('a','b')),p['date']))
            self.assertAlmostEqual(p['haircut'],r['haircut']*((3+i)/3)**r['exponent'])
            self.assertAlmostEqual(r['future'].loc[p['date']],p['adjusted'],places=5)
            points.append((p['date'],p['adjusted']))
        self.assertEqual(r['future'].index[-1],target+2*interval)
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
