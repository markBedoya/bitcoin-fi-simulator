import unittest
from unittest.mock import patch
import pandas as pd
from src.data_pipeline import load_prices
from src.model import bottoms

class DataTests(unittest.TestCase):
    def test_truncated_api(self):
        data=pd.DataFrame({'date':pd.to_datetime(['2026-06-30']), 'price_usd':[58525.]})
        with patch('src.data_pipeline.load_coinmetrics',return_value=(data,{'source':'API'})):
            merged,meta=load_prices()
        self.assertEqual(bottoms(merged.set_index('date').price_usd)['2026'][0],pd.Timestamp('2026-11-20'))
        self.assertEqual(merged.set_index('date').price_usd.loc['2026-06-30'],float(pd.read_csv('data/snapshot.csv').set_index('Date').loc['2026-06-30','Bitcoin Price']))
        self.assertTrue(meta['snapshot_used'])

    def test_overlapping_api_and_newer_low(self):
        data=pd.DataFrame({'date':pd.to_datetime(['2018-12-15','2026-06-30','2026-11-20','2026-11-21']), 'price_usd':[3185.,58525.,61000.,57000.]})
        with patch('src.data_pipeline.load_coinmetrics',return_value=(data,{'source':'API'})):
            merged,meta=load_prices()
        s=merged.set_index('date').price_usd
        self.assertEqual(s.loc['2026-11-20'],58287.09)
        self.assertEqual(s.loc['2018-12-15'],3185.)
        self.assertEqual(bottoms(s.loc[:'2026-11-20'])['2026'][0],pd.Timestamp('2026-11-20'))
        self.assertEqual(float(s.loc['2026-11-21']),57000.)
        self.assertEqual(bottoms(s)['2026'],(pd.Timestamp('2026-11-20'),58287.09))
