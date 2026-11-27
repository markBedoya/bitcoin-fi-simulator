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
        self.assertEqual(merged.set_index('date').price_usd.loc['2026-06-30'],58525.)
        self.assertTrue(meta['snapshot_used'])
