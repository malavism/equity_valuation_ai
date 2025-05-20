"""
Preprocessor module for cleaning and standardizing financial data.
"""

import logging
from typing import Dict, List, Union, Optional, Any, Tuple
import pandas as pd
import numpy as np
from pathlib import Path

from src.utils import save_dataframe, load_dataframe

logger = logging.getLogger(__name__)


class FinancialDataPreprocessor:
    """
    Class for preprocessing financial data before forecasting.
    
    Handles data cleaning, normalization, and transformation
    of financial data retrieved from various sources.
    """
    
    def __init__(self, data: Optional[pd.DataFrame] = None):
        """Initialize with optional data."""
        self.data = data
        self.transformations = []
    
    def load_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load data from a file."""
        self.data = load_dataframe(file_path)
        return self.data
    
    def save_processed_data(self, file_path: Union[str, Path]) -> None:
        """Save processed data to a file."""
        if self.data is None:
            raise ValueError("No data available to save")
        save_dataframe(self.data, file_path)
    
    def handle_missing_values(self, method: str = "ffill") -> pd.DataFrame:
        """
        Handle missing values in the data.
        
        Args:
            method: Method to handle missing values
                - 'ffill': Forward fill (use previous value)
                - 'bfill': Backward fill (use next value)
                - 'interpolate': Linear interpolation
                - 'drop': Drop rows with missing values
                - 'zero': Fill with zeros
                - 'mean': Fill with column mean
                - 'median': Fill with column median
        
        Returns:
            Processed DataFrame
        """
        if self.data is None:
            raise ValueError("No data available for processing")
        
        if method == "ffill":
            self.data = self.data.ffill()
        elif method == "bfill":
            self.data = self.data.bfill()
        elif method == "interpolate":
            self.data = self.data.interpolate(method='linear')
        elif method == "drop":
            self.data = self.data.dropna()
        elif method == "zero":
            self.data = self.data.fillna(0)
        elif method == "mean":
            self.data = self.data.fillna(self.data.mean())
        elif method == "median":
            self.data = self.data.fillna(self.data.median())
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        self.transformations.append(f"Handle missing values: {method}")
        logger.info(f"Handled missing values using method: {method}")
        return self.data
    
    def detect_outliers(self, columns: Optional[List[str]] = None, 
                       method: str = "zscore", threshold: float = 3.0) -> pd.DataFrame:
        """
        Detect outliers in the data.
        
        Args:
            columns: List of columns to check for outliers, None for all numeric columns
            method: Method to detect outliers
                - 'zscore': Z-score method
                - 'iqr': Interquartile range method
            threshold: Threshold for outlier detection
        
        Returns:
            DataFrame with an additional 'outlier' column marking outliers
        """
        if self.data is None:
            raise ValueError("No data available for processing")
        
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        result = self.data.copy()
        result['outlier'] = False
        
        for column in columns:
            if method == "zscore":
                # Z-score method
                z_scores = np.abs((self.data[column] - self.data[column].mean()) / self.data[column].std())
                result.loc[z_scores > threshold, 'outlier'] = True
            elif method == "iqr":
                # IQR method
                Q1 = self.data[column].quantile(0.25)
                Q3 = self.data[column].quantile(0.75)
                IQR = Q3 - Q1
                result.loc[(self.data[column] < Q1 - threshold * IQR) | 
                          (self.data[column] > Q3 + threshold * IQR), 'outlier'] = True
            else:
                raise ValueError(f"Unsupported outlier detection method: {method}")
        
        self.transformations.append(f"Detect outliers: {method} with threshold {threshold}")
        logger.info(f"Detected outliers using {method} method with threshold {threshold}")
        return result
    
    def handle_outliers(self, columns: Optional[List[str]] = None, 
                        method: str = "zscore", threshold: float = 3.0,
                        action: str = "cap") -> pd.DataFrame:
        """
        Detect and handle outliers in the data.
        
        Args:
            columns: List of columns to check for outliers, None for all numeric columns
            method: Method to detect outliers ('zscore' or 'iqr')
            threshold: Threshold for outlier detection
            action: Action to take for outliers
                - 'cap': Cap at threshold values
                - 'remove': Remove outlier rows
                - 'mean': Replace with column mean
                - 'median': Replace with column median
        
        Returns:
            Processed DataFrame
        """
        if self.data is None:
            raise ValueError("No data available for processing")
        
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Process each column
        for column in columns:
            if method == "zscore":
                # Z-score method
                z_scores = np.abs((self.data[column] - self.data[column].mean()) / self.data[column].std())
                outliers = z_scores > threshold
            elif method == "iqr":
                # IQR method
                Q1 = self.data[column].quantile(0.25)
                Q3 = self.data[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                outliers = (self.data[column] < lower_bound) | (self.data[column] > upper_bound)
            else:
                raise ValueError(f"Unsupported outlier detection method: {method}")
            
            # Handle outliers based on action
            if action == "cap":
                if method == "zscore":
                    mean, std = self.data[column].mean(), self.data[column].std()
                    self.data.loc[self.data[column] > mean + threshold * std, column] = mean + threshold * std
                    self.data.loc[self.data[column] < mean - threshold * std, column] = mean - threshold * std
                elif method == "iqr":
                    self.data.loc[self.data[column] > upper_bound, column] = upper_bound
                    self.data.loc[self.data[column] < lower_bound, column] = lower_bound
            elif action == "remove":
                self.data = self.data[~outliers]
            elif action == "mean":
                self.data.loc[outliers, column] = self.data[column].mean()
            elif action == "median":
                self.data.loc[outliers, column] = self.data[column].median()
            else:
                raise ValueError(f"Unsupported outlier handling action: {action}")
        
        self.transformations.append(f"Handle outliers: {method} with {action}")
        logger.info(f"Handled outliers using {method} method with {action} action")
        return self.data
    
    def normalize_data(self, columns: Optional[List[str]] = None, 
                      method: str = "minmax") -> pd.DataFrame:
        """
        Normalize numerical columns in the data.
        
        Args:
            columns: List of columns to normalize, None for all numeric columns
            method: Normalization method
                - 'minmax': Min-max scaling (0-1)
                - 'zscore': Z-score normalization
                - 'robust': Robust scaling using median and IQR
                - 'log': Log transformation
        
        Returns:
            Normalized DataFrame
        """
        if self.data is None:
            raise ValueError("No data available for processing")
        
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        result = self.data.copy()
        
        for column in columns:
            if method == "minmax":
                min_val = self.data[column].min()
                max_val = self.data[column].max()
                if max_val > min_val:
                    result[column] = (self.data[column] - min_val) / (max_val - min_val)
                else:
                    logger.warning(f"Column {column} has equal min and max values, skipping normalization")
            elif method == "zscore":
                mean = self.data[column].mean()
                std = self.data[column].std()
                if std > 0:
                    result[column] = (self.data[column] - mean) / std
                else:
                    logger.warning(f"Column {column} has zero standard deviation, skipping normalization")
            elif method == "robust":
                median = self.data[column].median()
                iqr = self.data[column].quantile(0.75) - self.data[column].quantile(0.25)
                if iqr > 0:
                    result[column] = (self.data[column] - median) / iqr
                else:
                    logger.warning(f"Column {column} has zero IQR, skipping normalization")
            elif method == "log":
                # Add a small constant to avoid log(0)
                min_val = self.data[column].min()
                if min_val <= 0:
                    offset = abs(min_val) + 1
                    result[column] = np.log(self.data[column] + offset)
                else:
                    result[column] = np.log(self.data[column])
            else:
                raise ValueError(f"Unsupported normalization method: {method}")
        
        self.data = result
        self.transformations.append(f"Normalize data: {method}")
        logger.info(f"Normalized data using {method} method")
        return self.data
    
    def calculate_financial_ratios(self) -> pd.DataFrame:
        """
        Calculate common financial ratios if the necessary columns are available.
        
        This method attempts to calculate financial ratios based on column names.
        It checks for common financial statement item names and calculates ratios
        if the required columns are present.
        
        Returns:
            DataFrame with additional ratio columns
        """
        if self.data is None:
            raise ValueError("No data available for processing")
        
        # List of potential column names for financial items
        revenue_cols = ['revenue', 'revenues', 'sales', 'total_revenue', 'net_revenue']
        profit_cols = ['net_income', 'profit', 'earnings', 'net_earnings']
        assets_cols = ['total_assets', 'assets']
        equity_cols = ['total_equity', 'equity', 'shareholders_equity']
        liabilities_cols = ['total_liabilities', 'liabilities']
        
        # Find matching columns
        cols = {key: None for key in ['revenue', 'profit', 'assets', 'equity', 'liabilities']}
        
        for col in self.data.columns:
            col_lower = col.lower()
            if cols['revenue'] is None and any(rc in col_lower for rc in revenue_cols):
                cols['revenue'] = col
            elif cols['profit'] is None and any(pc in col_lower for pc in profit_cols):
                cols['profit'] = col
            elif cols['assets'] is None and any(ac in col_lower for ac in assets_cols):
                cols['assets'] = col
            elif cols['equity'] is None and any(ec in col_lower for ec in equity_cols):
                cols['equity'] = col
            elif cols['liabilities'] is None and any(lc in col_lower for lc in liabilities_cols):
                cols['liabilities'] = col
        
        # Calculate ratios based on available columns
        if cols['profit'] is not None and cols['revenue'] is not None:
            self.data['profit_margin'] = self.data[cols['profit']] / self.data[cols['revenue']]
            logger.info("Calculated profit margin ratio")
        
        if cols['profit'] is not None and cols['assets'] is not None:
            self.data['return_on_assets'] = self.data[cols['profit']] / self.data[cols['assets']]
            logger.info("Calculated return on assets ratio")
        
        if cols['profit'] is not None and cols['equity'] is not None:
            self.data['return_on_equity'] = self.data[cols['profit']] / self.data[cols['equity']]
            logger.info("Calculated return on equity ratio")
        
        if cols['liabilities'] is not None and cols['assets'] is not None:
            self.data['debt_to_assets'] = self.data[cols['liabilities']] / self.data[cols['assets']]
            logger.info("Calculated debt to assets ratio")
        
        self.transformations.append("Calculate financial ratios")
        return self.data
    
    def transform_time_series(self, column: str, method: str = "diff", 
                             periods: int = 1) -> pd.DataFrame:
        """
        Apply time series transformations to make data stationary.
        
        Args:
            column: Column to transform
            method: Transformation method
                - 'diff': Difference transformation
                - 'pct_change': Percentage change
                - 'log_diff': Log difference (useful for data with exponential growth)
            periods: Number of periods to shift for the transformation
        
        Returns:
            Transformed DataFrame
        """
        if self.data is None:
            raise ValueError("No data available for processing")
        
        if column not in self.data.columns:
            raise ValueError(f"Column {column} not found in data")
        
        if method == "diff":
            new_col = f"{column}_diff"
            self.data[new_col] = self.data[column].diff(periods=periods)
            logger.info(f"Applied difference transformation to {column}")
        elif method == "pct_change":
            new_col = f"{column}_pct_change"
            self.data[new_col] = self.data[column].pct_change(periods=periods)
            logger.info(f"Applied percentage change transformation to {column}")
        elif method == "log_diff":
            # Handle negative values for log
            min_val = self.data[column].min()
            if min_val <= 0:
                offset = abs(min_val) + 1
                log_data = np.log(self.data[column] + offset)
            else:
                log_data = np.log(self.data[column])
            
            new_col = f"{column}_log_diff"
            self.data[new_col] = log_data.diff(periods=periods)
            logger.info(f"Applied log difference transformation to {column}")
        else:
            raise ValueError(f"Unsupported transformation method: {method}")
        
        self.transformations.append(f"Transform time series: {method} on {column}")
        return self.data
    
    def detect_nonstationarity(self, column: str) -> Dict[str, Any]:
        """
        Test for stationarity in a time series using Augmented Dickey-Fuller test.
        
        Args:
            column: Column to test for stationarity
        
        Returns:
            Dictionary with test results
        """
        try:
            from statsmodels.tsa.stattools import adfuller
        except ImportError:
            logger.error("statsmodels package is required for stationarity testing")
            raise ImportError("Please install statsmodels: pip install statsmodels")
        
        if self.data is None:
            raise ValueError("No data available for processing")
        
        if column not in self.data.columns:
            raise ValueError(f"Column {column} not found in data")
        
        # Perform Augmented Dickey-Fuller test
        result = adfuller(self.data[column].dropna())
        
        output = {
            'test_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': result[1] < 0.05  # Stationary if p-value < 0.05
        }
        
        logger.info(f"Stationarity test for {column}: {'Stationary' if output['is_stationary'] else 'Non-stationary'}")
        return output
    
    def add_seasonal_features(self, date_column: str) -> pd.DataFrame:
        """
        Add seasonal features based on a date column.
        
        Args:
            date_column: Date column name
        
        Returns:
            DataFrame with additional seasonal features
        """
        if self.data is None:
            raise ValueError("No data available for processing")
        
        if date_column not in self.data.columns:
            raise ValueError(f"Column {date_column} not found in data")
        
        # Ensure the column is datetime type
        if not pd.api.types.is_datetime64_any_dtype(self.data[date_column]):
            try:
                self.data[date_column] = pd.to_datetime(self.data[date_column])
            except Exception as e:
                raise ValueError(f"Failed to convert {date_column} to datetime: {e}")
        
        # Extract seasonal components
        self.data['year'] = self.data[date_column].dt.year
        self.data['quarter'] = self.data[date_column].dt.quarter
        self.data['month'] = self.data[date_column].dt.month
        self.data['day_of_week'] = self.data[date_column].dt.dayofweek
        self.data['is_quarter_end'] = self.data[date_column].dt.is_quarter_end.astype(int)
        self.data['is_month_end'] = self.data[date_column].dt.is_month_end.astype(int)
        
        self.transformations.append(f"Add seasonal features from {date_column}")
        logger.info(f"Added seasonal features from {date_column}")
        return self.data
    
    def process_pipeline(self, steps: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Apply a sequence of preprocessing steps.
        
        Args:
            steps: List of dictionaries with step details
                Each dict should have:
                - 'method': Method name (function in this class)
                - Other parameters required by the method
        
        Returns:
            Processed DataFrame
        """
        if self.data is None:
            raise ValueError("No data available for processing")
        
        for step in steps:
            method_name = step.pop('method', None)
            if not method_name:
                raise ValueError("Step missing 'method' key")
            
            method = getattr(self, method_name, None)
            if not method or not callable(method):
                raise ValueError(f"Method {method_name} not found or not callable")
            
            try:
                method(**step)
                logger.info(f"Successfully applied {method_name}")
            except Exception as e:
                logger.error(f"Error applying {method_name}: {e}")
                raise
        
        return self.data
    
    def get_transformation_summary(self) -> str:
        """Get a summary of applied transformations."""
        if not self.transformations:
            return "No transformations applied yet."
        
        return "\n".join([f"{i+1}. {t}" for i, t in enumerate(self.transformations)])


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Preprocess financial data")
    parser.add_argument("file_path", help="Path to the financial data file")
    parser.add_argument("--output", "-o", help="Output file path", default="processed_data.csv")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        preprocessor = FinancialDataPreprocessor()
        preprocessor.load_data(args.file_path)
        
        # Example preprocessing pipeline
        preprocessor.handle_missing_values(method="ffill")
        preprocessor.handle_outliers(method="iqr", action="cap")
        
        # Save processed data
        preprocessor.save_processed_data(args.output)
        
        print(f"Preprocessing complete. Data saved to {args.output}")
        print("\nTransformations applied:")
        print(preprocessor.get_transformation_summary())
    except Exception as e:
        print(f"Error: {e}")