"""
Forecaster module for predicting financial metrics using time series forecasting.
"""

import logging
import warnings
from pathlib import Path
from typing import Dict, List, Union, Optional, Any, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Import forecasting models
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    warnings.warn("Prophet not available. Install with: pip install prophet")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn("XGBoost not available. Install with: pip install xgboost")

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    warnings.warn("Statsmodels not available. Install with: pip install statsmodels")

from src.utils import ensure_dir_exists, save_dataframe, load_dataframe

# Configure logging
logger = logging.getLogger(__name__)


class FinancialForecaster:
    """
    Class for forecasting financial metrics using time series models.
    
    Supports multiple forecasting methods:
    - Prophet (Facebook's time series forecasting library)
    - XGBoost (for regression-based forecasting)
    - ARIMA/SARIMA (classical time series models)
    """
    
    SUPPORTED_MODELS = ["prophet", "xgboost", "arima", "sarima"]
    
    def __init__(self, data: Optional[pd.DataFrame] = None, 
                date_column: str = "date", 
                target_column: str = "value",
                model_type: str = "prophet"):
        """
        Initialize the forecaster.
        
        Args:
            data: DataFrame with time series data
            date_column: Name of the date column
            target_column: Name of the target column to forecast
            model_type: Type of forecasting model to use
        """
        self.data = data
        self.date_column = date_column
        self.target_column = target_column
        self.model_type = model_type.lower()
        self.model = None
        self.forecast = None
        self.metrics = {}
        
        # Validate model type
        if self.model_type not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model type: {model_type}. " 
                            f"Supported types: {', '.join(self.SUPPORTED_MODELS)}")
        
        # Check model availability
        if self.model_type == "prophet" and not PROPHET_AVAILABLE:
            raise ImportError("Prophet is not available. Install with: pip install prophet")
        elif self.model_type in ["xgboost"] and not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not available. Install with: pip install xgboost")
        elif self.model_type in ["arima", "sarima"] and not STATSMODELS_AVAILABLE:
            raise ImportError("Statsmodels is not available. Install with: pip install statsmodels")
    
    def load_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load data from a file and set it as the current dataset."""
        self.data = load_dataframe(file_path)
        logger.info(f"Loaded data from {file_path} with shape {self.data.shape}")
        return self.data
    
    def save_forecast(self, file_path: Union[str, Path]) -> None:
        """Save the forecast to a file."""
        if self.forecast is None:
            raise ValueError("No forecast available to save")
        save_dataframe(self.forecast, file_path)
        logger.info(f"Saved forecast to {file_path}")
    
    def _prepare_data(self) -> pd.DataFrame:
        """
        Prepare data for forecasting.
        
        Returns:
            Processed DataFrame ready for forecasting
        """
        if self.data is None:
            raise ValueError("No data available for forecasting")
        
        # Make a copy to avoid modifying the original
        df = self.data.copy()
        
        # Ensure date column is datetime
        if not pd.api.types.is_datetime64_any_dtype(df[self.date_column]):
            df[self.date_column] = pd.to_datetime(df[self.date_column])
        
        # Sort by date
        df = df.sort_values(by=self.date_column)
        
        # Check for missing values
        if df[self.target_column].isnull().any():
            logger.warning(f"Target column '{self.target_column}' contains missing values. Filling with forward fill.")
            df[self.target_column] = df[self.target_column].ffill()
        
        return df
    
    def _prepare_prophet_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare data specifically for Prophet.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame formatted for Prophet
        """
        # Prophet requires columns named 'ds' and 'y'
        prophet_df = df[[self.date_column, self.target_column]].copy()
        prophet_df.columns = ['ds', 'y']
        return prophet_df
    
    def _prepare_xgboost_data(self, df: pd.DataFrame, lag_periods: List[int] = [1, 2, 3, 4],
                             include_date_features: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prepare data for XGBoost by creating lagged features.
        
        Args:
            df: Input DataFrame
            lag_periods: List of lag periods to include
            include_date_features: Whether to include date-based features
            
        Returns:
            X_train, y_train for XGBoost
        """
        # Create a copy with only necessary columns
        xgb_df = df[[self.date_column, self.target_column]].copy()
        
        # Create lagged features
        for lag in lag_periods:
            xgb_df[f'lag_{lag}'] = xgb_df[self.target_column].shift(lag)
        
        # Add date features if requested
        if include_date_features:
            xgb_df['month'] = xgb_df[self.date_column].dt.month
            xgb_df['quarter'] = xgb_df[self.date_column].dt.quarter
            xgb_df['year'] = xgb_df[self.date_column].dt.year
            
            # Optionally add cyclical encoding for month and quarter
            xgb_df['month_sin'] = np.sin(2 * np.pi * xgb_df['month'] / 12)
            xgb_df['month_cos'] = np.cos(2 * np.pi * xgb_df['month'] / 12)
            xgb_df['quarter_sin'] = np.sin(2 * np.pi * xgb_df['quarter'] / 4)
            xgb_df['quarter_cos'] = np.cos(2 * np.pi * xgb_df['quarter'] / 4)
        
        # Drop rows with NaN (from lagging)
        xgb_df = xgb_df.dropna()
        
        # Split into X and y
        y = xgb_df[self.target_column]
        X = xgb_df.drop([self.target_column, self.date_column], axis=1)
        
        return X, y
    
    def train_prophet(self, seasonality_mode: str = 'multiplicative', 
                     yearly_seasonality: bool = True,
                     weekly_seasonality: bool = False,
                     daily_seasonality: bool = False,
                     changepoint_prior_scale: float = 0.05) -> "Prophet":
        """
        Train a Prophet model on the data.
        
        Args:
            seasonality_mode: Type of seasonality ('additive' or 'multiplicative')
            yearly_seasonality: Whether to include yearly seasonality
            weekly_seasonality: Whether to include weekly seasonality
            daily_seasonality: Whether to include daily seasonality
            changepoint_prior_scale: Flexibility in detecting changepoints
            
        Returns:
            Trained Prophet model
        """
        df = self._prepare_data()
        prophet_df = self._prepare_prophet_data(df)
        
        # Initialize and fit Prophet model
        model = Prophet(
            seasonality_mode=seasonality_mode,
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=daily_seasonality,
            changepoint_prior_scale=changepoint_prior_scale
        )
        
        logger.info("Fitting Prophet model...")
        model.fit(prophet_df)
        logger.info("Prophet model fitted successfully")
        
        self.model = model
        self.model_type = "prophet"
        return model
    
    def train_xgboost(self, lag_periods: List[int] = [1, 2, 3, 4, 12],
                     include_date_features: bool = True,
                     params: Optional[Dict[str, Any]] = None) -> xgb.Booster:
        """
        Train an XGBoost model on the data.
        
        Args:
            lag_periods: List of lag periods to include
            include_date_features: Whether to include date-based features
            params: XGBoost parameters
            
        Returns:
            Trained XGBoost model
        """
        df = self._prepare_data()
        X, y = self._prepare_xgboost_data(df, lag_periods, include_date_features)
        
        # Default XGBoost parameters if not provided
        if params is None:
            params = {
                'objective': 'reg:squarederror',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'reg_alpha': 0,
                'reg_lambda': 1
            }
        
        # Create and train XGBoost model
        model = xgb.XGBRegressor(**params)
        
        logger.info("Fitting XGBoost model...")
        model.fit(X, y)
        logger.info("XGBoost model fitted successfully")
        
        # Save feature names and model
        self.xgb_feature_names = X.columns.tolist()
        self.model = model
        self.model_type = "xgboost"
        return model
    
    def train_arima(self, order: Tuple[int, int, int] = (1, 1, 1),
                   seasonal_order: Optional[Tuple[int, int, int, int]] = None) -> Union[ARIMA, SARIMAX]:
        """
        Train an ARIMA or SARIMA model on the data.
        
        Args:
            order: ARIMA order (p, d, q)
            seasonal_order: Seasonal order (P, D, Q, s) for SARIMA
            
        Returns:
            Trained ARIMA or SARIMA model
        """
        df = self._prepare_data()
        
        # Extract the target series
        series = df[self.target_column]
        
        if seasonal_order is not None:
            # SARIMA model
            logger.info(f"Fitting SARIMA model with order={order}, seasonal_order={seasonal_order}")
            model = SARIMAX(series, order=order, seasonal_order=seasonal_order)
            self.model_type = "sarima"
        else:
            # ARIMA model
            logger.info(f"Fitting ARIMA model with order={order}")
            model = ARIMA(series, order=order)
            self.model_type = "arima"
        
        # Fit the model
        fitted_model = model.fit()
        logger.info(f"{self.model_type.upper()} model fitted successfully")
        
        self.model = fitted_model
        return fitted_model
    
    def forecast(self, periods: int = 12, 
               freq: str = 'M', 
               include_history: bool = True,
               prediction_interval: float = 0.9,
               scenarios: bool = False) -> pd.DataFrame:
        """
        Generate a forecast using the trained model.
        
        Args:
            periods: Number of periods to forecast
            freq: Frequency of the forecast (e.g., 'D', 'W', 'M', 'Q', 'Y')
            include_history: Whether to include historical data in the result
            prediction_interval: Width of prediction intervals (0-1)
            scenarios: Whether to generate base/bull/bear scenarios
            
        Returns:
            DataFrame with the forecast
        """
        if self.model is None:
            raise ValueError("No trained model available. Train a model first.")
        
        df = self._prepare_data()
        
        # Generate forecast based on model type
        if self.model_type == "prophet":
            forecast_df = self._forecast_prophet(periods, freq, prediction_interval)
        elif self.model_type == "xgboost":
            forecast_df = self._forecast_xgboost(periods, freq, prediction_interval)
        elif self.model_type in ["arima", "sarima"]:
            forecast_df = self._forecast_arima(periods, freq, prediction_interval)
        else:
            raise ValueError(f"Forecasting not implemented for model type: {self.model_type}")
        
        # Add scenarios if requested
        if scenarios:
            forecast_df = self._add_scenarios(forecast_df, prediction_interval)
        
        # Include history if requested
        if include_history:
            # Prepare historical data
            history_df = df[[self.date_column, self.target_column]].copy()
            history_df.columns = ['ds', 'y']
            history_df['yhat'] = history_df['y']
            history_df['is_history'] = True
            
            # Mark forecast as not history
            forecast_df['is_history'] = False
            
            # Combine history and forecast
            result = pd.concat([history_df, forecast_df], axis=0)
            result = result.sort_values('ds')
        else:
            result = forecast_df
        
        self.forecast = result
        logger.info(f"Generated forecast for {periods} periods with frequency '{freq}'")
        return result
    
    def _forecast_prophet(self, periods: int, freq: str, 
                         prediction_interval: float) -> pd.DataFrame:
        """Generate forecast using Prophet model."""
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        
        # Generate forecast
        forecast = self.model.predict(future)
        
        # Calculate interval width based on prediction_interval
        interval_width = prediction_interval
        self.model.interval_width = interval_width
        
        # Select relevant columns
        result = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
        
        # Only keep future periods
        if self.data is not None:
            max_history_date = self.data[self.date_column].max()
            result = result[result['ds'] > max_history_date]
        
        return result
    
    def _forecast_xgboost(self, periods: int, freq: str, 
                         prediction_interval: float) -> pd.DataFrame:
        """Generate forecast using XGBoost model."""
        df = self._prepare_data()
        
        # Get the last date in the data
        last_date = df[self.date_column].max()
        
        # Generate future dates
        future_dates = pd.date_range(start=last_date, periods=periods+1, freq=freq)[1:]
        
        # Initialize forecast dataframe
        forecast = pd.DataFrame({'ds': future_dates})
        
        # Get the most recent values for lag features
        recent_values = df[self.target_column].tail(max(self.xgb_feature_names)).values
        
        # Generate predictions one step at a time
        predictions = []
        prediction_lower = []
        prediction_upper = []
        
        for i in range(periods):
            # Create features for this step
            features = {}
            
            # Add lag features
            for j, feature in enumerate(self.xgb_feature_names):
                if feature.startswith('lag_'):
                    lag = int(feature.split('_')[1])
                    if i < lag:
                        # Use historical data
                        features[feature] = recent_values[-lag+i]
                    else:
                        # Use previous predictions
                        features[feature] = predictions[i-lag]
                elif feature in ['month', 'quarter', 'year', 'month_sin', 'month_cos', 'quarter_sin', 'quarter_cos']:
                    # Add date features
                    date = future_dates[i]
                    if feature == 'month':
                        features[feature] = date.month
                    elif feature == 'quarter':
                        features[feature] = (date.month - 1) // 3 + 1
                    elif feature == 'year':
                        features[feature] = date.year
                    elif feature == 'month_sin':
                        features[feature] = np.sin(2 * np.pi * date.month / 12)
                    elif feature == 'month_cos':
                        features[feature] = np.cos(2 * np.pi * date.month / 12)
                    elif feature == 'quarter_sin':
                        quarter = (date.month - 1) // 3 + 1
                        features[feature] = np.sin(2 * np.pi * quarter / 4)
                    elif feature == 'quarter_cos':
                        quarter = (date.month - 1) // 3 + 1
                        features[feature] = np.cos(2 * np.pi * quarter / 4)
            
            # Make prediction
            X_pred = pd.DataFrame([features])
            pred = self.model.predict(X_pred)[0]
            predictions.append(pred)
            
            # Calculate prediction intervals (simple approach)
            # In a real implementation, you might want to use quantile regression or bootstrapping
            std_dev = df[self.target_column].std() * 0.5  # Using a fraction of historical std dev
            z_score = 1.96  # For 95% confidence interval
            if prediction_interval != 0.95:
                # Adjust z-score for different prediction intervals
                from scipy.stats import norm
                p = 0.5 + prediction_interval / 2
                z_score = norm.ppf(p)
            
            prediction_lower.append(pred - z_score * std_dev)
            prediction_upper.append(pred + z_score * std_dev)
        
        # Add predictions to forecast dataframe
        forecast['yhat'] = predictions
        forecast['yhat_lower'] = prediction_lower
        forecast['yhat_upper'] = prediction_upper
        
        return forecast
    
    def _forecast_arima(self, periods: int, freq: str, 
                       prediction_interval: float) -> pd.DataFrame:
        """Generate forecast using ARIMA/SARIMA model."""
        # Get the last date in the data
        last_date = self.data[self.date_column].max()
        
        # Generate future dates
        future_dates = pd.date_range(start=last_date, periods=periods+1, freq=freq)[1:]
        
        # Generate forecast
        forecast_result = self.model.get_forecast(steps=periods)
        
        # Get the prediction and confidence intervals
        mean_forecast = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int(alpha=1-prediction_interval)
        
        # Create the forecast dataframe
        forecast = pd.DataFrame({
            'ds': future_dates,
            'yhat': mean_forecast.values,
            'yhat_lower': conf_int.iloc[:, 0].values,
            'yhat_upper': conf_int.iloc[:, 1].values
        })
        
        return forecast
    
    def _add_scenarios(self, forecast_df: pd.DataFrame, 
                      prediction_interval: float) -> pd.DataFrame:
        """
        Add base/bull/bear scenarios to the forecast.
        
        Args:
            forecast_df: Forecast DataFrame
            prediction_interval: Width of prediction intervals
            
        Returns:
            DataFrame with scenarios added
        """
        # Base scenario is the mean forecast (yhat)
        forecast_df['scenario_base'] = forecast_df['yhat']
        
        # Bull scenario is the upper bound
        forecast_df['scenario_bull'] = forecast_df['yhat_upper']
        
        # Bear scenario is the lower bound
        forecast_df['scenario_bear'] = forecast_df['yhat_lower']
        
        # Alternatively, we could define custom scenarios:
        # forecast_df['scenario_bull'] = forecast_df['yhat'] * 1.2  # 20% higher
        # forecast_df['scenario_bear'] = forecast_df['yhat'] * 0.8  # 20% lower
        
        return forecast_df
    
    def evaluate_model(self, test_size: float = 0.2, 
                      metrics: List[str] = ['mse', 'rmse', 'mape', 'mae']) -> Dict[str, float]:
        """
        Evaluate the model using historical data.
        
        Args:
            test_size: Proportion of data to use for testing
            metrics: List of metrics to calculate
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("No trained model available. Train a model first.")
        
        df = self._prepare_data()
        
        # Split data into train/test
        train_size = int(len(df) * (1 - test_size))
        train_df = df.iloc[:train_size]
        test_df = df.iloc[train_size:]
        
        # Train on a subset of data
        if self.model_type == "prophet":
            prophet_train = self._prepare_prophet_data(train_df)
            model = Prophet(
                seasonality_mode=getattr(self.model, 'seasonality_mode', 'multiplicative'),
                yearly_seasonality=getattr(self.model, 'yearly_seasonality', True),
                weekly_seasonality=getattr(self.model, 'weekly_seasonality', False),
                daily_seasonality=getattr(self.model, 'daily_seasonality', False),
                changepoint_prior_scale=getattr(self.model, 'changepoint_prior_scale', 0.05)
            )
            model.fit(prophet_train)
            
            # Make predictions on test set
            future = pd.DataFrame({'ds': test_df[self.date_column]})
            predictions = model.predict(future)
            actual = test_df[self.target_column].values
            predicted = predictions['yhat'].values
            
        elif self.model_type == "xgboost":
            X_train, y_train = self._prepare_xgboost_data(train_df)
            model = xgb.XGBRegressor(**self.model.get_params())
            model.fit(X_train, y_train)
            
            # Generate features for test set
            # This is a simplified approach; in practice, we'd need to ensure proper lagging
            X_test, y_test = self._prepare_xgboost_data(df)
            X_test = X_test.tail(len(test_df))
            
            actual = test_df[self.target_column].values
            predicted = model.predict(X_test)
            
        elif self.model_type in ["arima", "sarima"]:
            # Re-train model on training data
            train_series = train_df[self.target_column]
            
            if self.model_type == "arima":
                model = ARIMA(train_series, order=self.model.model.order)
                fitted_model = model.fit()
            else:  # SARIMA
                model = SARIMAX(train_series, 
                               order=self.model.model.order,
                               seasonal_order=self.model.model.seasonal_order)
                fitted_model = model.fit()
            
            # Make predictions
            predictions = fitted_model.get_forecast(steps=len(test_df))
            actual = test_df[self.target_column].values
            predicted = predictions.predicted_mean.values
        
        # Calculate metrics
        results = {}
        for metric in metrics:
            if metric.lower() == 'mse':
                results['mse'] = np.mean((actual - predicted) ** 2)
            elif metric.lower() == 'rmse':
                results['rmse'] = np.sqrt(np.mean((actual - predicted) ** 2))
            elif metric.lower() == 'mae':
                results['mae'] = np.mean(np.abs(actual - predicted))
            elif metric.lower() == 'mape':
                # Avoid division by zero
                mask = actual != 0
                if mask.sum() > 0:
                    results['mape'] = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
                else:
                    results['mape'] = np.nan
        
        self.metrics = results
        logger.info(f"Model evaluation results: {results}")
        return results
    
    def plot_forecast(self, include_history: bool = True, 
                     include_intervals: bool = True,
                     include_scenarios: bool = False,
                     figsize: Tuple[int, int] = (12, 6),
                     output_file: Optional[Union[str, Path]] = None) -> plt.Figure:
        """
        Plot the forecast.
        
        Args:
            include_history: Whether to include historical data
            include_intervals: Whether to include prediction intervals
            include_scenarios: Whether to include scenarios
            figsize: Figure size
            output_file: Path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        if self.forecast is None:
            raise ValueError("No forecast available. Generate a forecast first.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot historical data if available and requested
        if include_history and 'is_history' in self.forecast.columns:
            history = self.forecast[self.forecast['is_history']]
            future = self.forecast[~self.forecast['is_history']]
            
            # Plot historical values
            ax.plot(history['ds'], history['y'], 'k.-', label='Historical')
            
            # Plot forecast
            ax.plot(future['ds'], future['yhat'], 'b-', label='Forecast')
            
            # Add prediction intervals
            if include_intervals and 'yhat_lower' in future.columns and 'yhat_upper' in future.columns:
                ax.fill_between(future['ds'], future['yhat_lower'], future['yhat_upper'], 
                              color='blue', alpha=0.2, label='Prediction Interval')
            
            # Add scenarios
            if include_scenarios and 'scenario_bull' in future.columns and 'scenario_bear' in future.columns:
                ax.plot(future['ds'], future['scenario_bull'], 'g--', label='Bull Scenario')
                ax.plot(future['ds'], future['scenario_bear'], 'r--', label='Bear Scenario')
        else:
            # Plot only the forecast
            ax.plot(self.forecast['ds'], self.forecast['yhat'], 'b-', label='Forecast')
            
            # Add prediction intervals
            if include_intervals and 'yhat_lower' in self.forecast.columns and 'yhat_upper' in self.forecast.columns:
                ax.fill_between(self.forecast['ds'], self.forecast['yhat_lower'], self.forecast['yhat_upper'], 
                              color='blue', alpha=0.2, label='Prediction Interval')
            
            # Add scenarios
            if include_scenarios and 'scenario_bull' in self.forecast.columns and 'scenario_bear' in self.forecast.columns:
                ax.plot(self.forecast['ds'], self.forecast['scenario_bull'], 'g--', label='Bull Scenario')
                ax.plot(self.forecast['ds'], self.forecast['scenario_bear'], 'r--', label='Bear Scenario')
        
        # Set labels and title
        ax.set_xlabel('Date')
        ax.set_ylabel(self.target_column)
        ax.set_title(f'{self.target_column} Forecast using {self.model_type.upper()}')
        ax.legend()
        
        # Format x-axis dates
        fig.autofmt_xdate()
        
        # Save the plot if requested
        if output_file:
            output_file = Path(output_file)
            ensure_dir_exists(output_file.parent)
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            logger.info(f"Saved forecast plot to {output_file}")
        
        return fig
    
    def get_forecast_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the forecast.
        
        Returns:
            Dictionary with forecast summary statistics
        """
        if self.forecast is None:
            raise ValueError("No forecast available. Generate a forecast first.")
        
        # Filter to future periods only
        if 'is_history' in self.forecast.columns:
            future = self.forecast[~self.forecast['is_history']]
        else:
            future = self.forecast
        
        # Calculate summary statistics
        summary = {
            'model_type': self.model_type,
            'forecast_periods': len(future),
            'forecast_start': future['ds'].min().strftime('%Y-%m-%d'),
            'forecast_end': future['ds'].max().strftime('%Y-%m-%d'),
            'mean_forecast': future['yhat'].mean(),
            'min_forecast': future['yhat'].min(),
            'max_forecast': future['yhat'].max(),
            'growth_rate': ((future['yhat'].iloc[-1] / future['yhat'].iloc[0]) - 1) * 100 
                          if len(future) > 1 else 0,
        }
        
        # Add metrics if available
        if self.metrics:
            summary.update(self.metrics)
        
        return summary


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Forecast financial metrics")
    parser.add_argument("file_path", help="Path to the data file")
    parser.add_argument("--date-col", help="Date column name", default="date")
    parser.add_argument("--target-col", help="Target column name to forecast", default="value")
    parser.add_argument("--model", choices=["prophet", "xgboost", "arima", "sarima"], default="prophet", help="Model type")
    parser.add_argument("--periods", type=int, default=12, help="Number of periods to forecast")
    parser.add_argument("--freq", default="M", help="Frequency of forecast (D, W, M, Q, Y)")
    parser.add_argument("--output", "-o", help="Output file for forecast data")
    parser.add_argument("--plot", help="Output file for forecast plot")
    parser.add_argument("--eval", action="store_true", help="Evaluate model performance")
    parser.add_argument("--scenarios", action="store_true", help="Generate base/bull/bear scenarios")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Initialize forecaster
        forecaster = FinancialForecaster(
            date_column=args.date_col,
            target_column=args.target_col,
            model_type=args.model
        )
        
        # Load data
        forecaster.load_data(args.file_path)
        
        # Train model based on type
        if args.model == "prophet":
            forecaster.train_prophet()
        elif args.model == "xgboost":
            forecaster.train_xgboost()
        elif args.model == "arima":
            forecaster.train_arima()
        elif args.model == "sarima":
            forecaster.train_arima(seasonal_order=(1, 1, 1, 12))  # Example seasonal order
        
        # Evaluate model if requested
        if args.eval:
            metrics = forecaster.evaluate_model()
            print("Model Evaluation Metrics:")
            for metric, value in metrics.items():
                print(f"  - {metric.upper()}: {value:.4f}")
            print()
        
        # Generate forecast
        forecast = forecaster.forecast(
            periods=args.periods, 
            freq=args.freq,
            scenarios=args.scenarios
        )
        
        # Print forecast summary
        summary = forecaster.get_forecast_summary()
        print("\nForecast Summary:")
        print(f"  - Model: {summary['model_type'].upper()}")
        print(f"  - Periods: {summary['forecast_periods']}")
        print(f"  - From: {summary['forecast_start']} to {summary['forecast_end']}")
        print(f"  - Mean forecast: {summary['mean_forecast']:.4f}")
        print(f"  - Growth rate: {summary['growth_rate']:.2f}%")
        
        # Save forecast to file if requested
        if args.output:
            forecaster.save_forecast(args.output)
            print(f"\nForecast saved to {args.output}")
        
        # Generate and save plot if requested
        if args.plot:
            forecaster.plot_forecast(include_scenarios=args.scenarios, output_file=args.plot)
            print(f"Forecast plot saved to {args.plot}")
        
    except Exception as e:
        print(f"Error: {e}")