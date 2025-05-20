"""
Test suite for the AI-Powered Equity Valuation Dashboard.
"""

import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)

# Import local modules
try:
    from src.utils import ensure_dir_exists, save_dataframe, load_dataframe
    from src.preprocessor import FinancialDataPreprocessor
    from src.forecaster import FinancialForecaster
    from src.dcf_model import DCFModel
except ImportError:
    print("Unable to import local modules. Make sure you're running this from the project root directory.")
    raise


class TestUtils(unittest.TestCase):
    """Test utility functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Tear down test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_ensure_dir_exists(self):
        """Test ensure_dir_exists function."""
        test_dir = Path(self.temp_dir) / "test_dir"
        
        # Directory should not exist initially
        self.assertFalse(test_dir.exists())
        
        # Create directory
        created_dir = ensure_dir_exists(test_dir)
        
        # Directory should exist now
        self.assertTrue(test_dir.exists())
        self.assertTrue(created_dir.exists())
        self.assertEqual(test_dir, created_dir)
    
    def test_save_and_load_dataframe(self):
        """Test save_dataframe and load_dataframe functions."""
        # Create a test DataFrame
        df = pd.DataFrame({
            'date': pd.date_range(start='2020-01-01', periods=5, freq='Y'),
            'value': np.random.rand(5) * 100
        })
        
        # Save DataFrame to CSV
        csv_path = Path(self.temp_dir) / "test_data.csv"
        save_dataframe(df, csv_path)
        
        # Verify file exists
        self.assertTrue(csv_path.exists())
        
        # Load DataFrame
        loaded_df = load_dataframe(csv_path)
        
        # Verify data
        pd.testing.assert_frame_equal(df, loaded_df)


class TestPreprocessor(unittest.TestCase):
    """Test FinancialDataPreprocessor."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a test DataFrame with financial data
        self.financial_data = pd.DataFrame({
            'date': pd.date_range(start='2015-01-01', periods=6, freq='Y'),
            'revenue': [100, 120, 150, 200, 250, 300],
            'free_cash_flow': [10, 15, 20, 30, 40, 45],
            'operating_cash_flow': [20, 25, 35, 50, 60, 70],
            'capital_expenditure': [-10, -10, -15, -20, -20, -25]
        })
        
        # Add some missing values
        self.financial_data.loc[2, 'free_cash_flow'] = np.nan
        
        # Add an outlier
        self.financial_data.loc[5, 'free_cash_flow'] = 100
    
    def test_handle_missing_values(self):
        """Test handling of missing values."""
        preprocessor = FinancialDataPreprocessor(self.financial_data.copy())
        processed_data = preprocessor.handle_missing_values(method="ffill")
        
        # Verify missing value was filled with forward fill
        self.assertFalse(processed_data['free_cash_flow'].isnull().any())
        self.assertEqual(processed_data.loc[2, 'free_cash_flow'], 15)  # Should be filled with previous value
    
    def test_handle_outliers(self):
        """Test handling of outliers."""
        preprocessor = FinancialDataPreprocessor(self.financial_data.copy())
        processed_data = preprocessor.handle_outliers(
            columns=['free_cash_flow'], 
            method="iqr", 
            action="cap"
        )
        
        # Verify outlier was capped
        self.assertLess(processed_data.loc[5, 'free_cash_flow'], 100)
    
    def test_calculate_financial_ratios(self):
        """Test calculation of financial ratios."""
        # First handle missing value to avoid issues in ratio calculation
        preprocessor = FinancialDataPreprocessor(self.financial_data.copy())
        preprocessor.handle_missing_values(method="ffill")
        
        # Calculate ratios
        processed_data = preprocessor.calculate_financial_ratios()
        
        # Verify FCF margin was calculated
        self.assertIn('fcf_margin', processed_data.columns)
        
        # Check first value
        expected_margin = self.financial_data.loc[0, 'free_cash_flow'] / self.financial_data.loc[0, 'revenue']
        self.assertAlmostEqual(processed_data.loc[0, 'fcf_margin'], expected_margin)


class TestForecaster(unittest.TestCase):
    """Test FinancialForecaster."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a test DataFrame with financial time series data
        self.financial_data = pd.DataFrame({
            'date': pd.date_range(start='2015-01-01', periods=6, freq='Y'),
            'revenue': [100, 120, 150, 200, 250, 300]
        })
    
    def test_prepare_data(self):
        """Test data preparation."""
        forecaster = FinancialForecaster(
            data=self.financial_data,
            date_column='date',
            target_column='revenue',
            model_type='prophet'
        )
        
        prepared_data = forecaster._prepare_data()
        
        # Verify data is sorted by date
        self.assertTrue(prepared_data['date'].equals(prepared_data['date'].sort_values()))
        
        # Verify data is not modified
        pd.testing.assert_frame_equal(prepared_data, self.financial_data)
    
    def test_prophet_data_preparation(self):
        """Test data preparation for Prophet."""
        forecaster = FinancialForecaster(
            data=self.financial_data,
            date_column='date',
            target_column='revenue',
            model_type='prophet'
        )
        
        prophet_data = forecaster._prepare_prophet_data(self.financial_data)
        
        # Verify column names are changed to ds and y
        self.assertIn('ds', prophet_data.columns)
        self.assertIn('y', prophet_data.columns)
        self.assertEqual(len(prophet_data.columns), 2)
        
        # Verify data is preserved
        self.assertEqual(prophet_data.shape, (6, 2))
        self.assertEqual(prophet_data['y'].sum(), self.financial_data['revenue'].sum())


class TestDCFModel(unittest.TestCase):
    """Test DCFModel."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.dcf = DCFModel(
            wacc=0.10,
            terminal_growth=0.03,
            forecast_years=5,
            tax_rate=0.25
        )
        
        # Set company info
        self.dcf.set_company_info(
            name='Test Company',
            ticker='TEST',
            current_price=100.0,
            shares_outstanding=10.0,  # 10 million shares
            total_debt=200.0,  # $200 million
            cash_equivalents=50.0  # $50 million
        )
    
    def test_create_manual_forecast(self):
        """Test manual forecast creation."""
        forecast = self.dcf.create_manual_forecast(
            base_year=2020,
            base_revenue=100.0,
            base_fcf_margin=0.15,
            revenue_growth_rates=[0.10, 0.12, 0.15, 0.10, 0.08]
        )
        
        # Verify forecast years
        self.assertEqual(len(forecast), 6)  # 5 forecast years + terminal year
        self.assertEqual(forecast.index[0], 2020)
        self.assertEqual(forecast.index[-1], 2025)
        
        # Verify revenue growth
        self.assertEqual(forecast.loc[2020, 'revenue'], 100.0)
        self.assertAlmostEqual(forecast.loc[2021, 'revenue'], 110.0)  # 100 * (1 + 0.10)
        
        # Verify FCF calculation
        self.assertAlmostEqual(forecast.loc[2020, 'fcf'], 15.0)  # 100 * 0.15
    
    def test_calculate_dcf_valuation(self):
        """Test DCF valuation calculation."""
        # Create a forecast first
        self.dcf.create_manual_forecast(
            base_year=2020,
            base_revenue=100.0,
            base_fcf_margin=0.15,
            revenue_growth_rates=0.10  # 10% annual growth
        )
        
        # Calculate valuation
        valuation = self.dcf.calculate_dcf_valuation()
        
        # Verify valuation contains the expected data
        self.assertIn('discounted_fcf', valuation.columns)
        self.assertIn('terminal_value', valuation.loc[2024].index)
        
        # Get summary
        summary = self.dcf.get_valuation_summary()
        
        # Verify summary contains key metrics
        self.assertIn('enterprise_value', summary)
        self.assertIn('share_price', summary)
        self.assertIn('upside_potential', summary)
        
        # Basic check on enterprise value
        self.assertGreater(summary['enterprise_value'], 0)
        
        # Check equity value calculation (EV - net debt)
        net_debt = 200.0 - 50.0  # total_debt - cash_equivalents
        self.assertAlmostEqual(summary['equity_value'], summary['enterprise_value'] - net_debt)
        
        # Check share price calculation (equity value / shares outstanding)
        self.assertAlmostEqual(summary['share_price'], summary['equity_value'] / 10.0)


if __name__ == '__main__':
    unittest.main()