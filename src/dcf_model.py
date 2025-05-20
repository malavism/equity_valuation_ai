"""
DCF (Discounted Cash Flow) model module for calculating intrinsic value of companies.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Union, Optional, Any, Tuple
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from src.utils import save_dataframe, load_dataframe, ensure_dir_exists

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

# Default model parameters
DEFAULT_WACC = float(os.getenv("DEFAULT_WACC", 0.08))  # 8% weighted average cost of capital
DEFAULT_TERMINAL_GROWTH = float(os.getenv("DEFAULT_TERMINAL_GROWTH", 0.025))  # 2.5% terminal growth rate
DEFAULT_FORECAST_YEARS = int(os.getenv("DEFAULT_FORECAST_YEARS", 5))  # 5-year forecast period
DEFAULT_TAX_RATE = float(os.getenv("DEFAULT_TAX_RATE", 0.21))  # 21% corporate tax rate


class DCFModel:
    """
    Discounted Cash Flow model for company valuation.
    
    Implements a standard DCF valuation model with:
    - Multi-stage cash flow projection
    - Terminal value calculation
    - Discount rate (WACC) adjustment
    - Sensitivity analysis
    """
    
    def __init__(self, 
                wacc: float = DEFAULT_WACC,
                terminal_growth: float = DEFAULT_TERMINAL_GROWTH,
                forecast_years: int = DEFAULT_FORECAST_YEARS,
                tax_rate: float = DEFAULT_TAX_RATE):
        """
        Initialize the DCF model with parameters.
        
        Args:
            wacc: Weighted Average Cost of Capital (discount rate)
            terminal_growth: Long-term growth rate for terminal value
            forecast_years: Number of years to explicitly forecast
            tax_rate: Corporate tax rate
        """
        self.wacc = wacc
        self.terminal_growth = terminal_growth
        self.forecast_years = forecast_years
        self.tax_rate = tax_rate
        
        # Financial data
        self.historical_data = None  # Historical financial data
        self.forecast_data = None    # Forecasted financial data
        self.valuation_data = None   # Results of DCF valuation
        self.company_info = {        # Company information
            'name': '',
            'ticker': '',
            'current_price': None,
            'shares_outstanding': None,
            'total_debt': None,
            'cash_equivalents': None,
            'currency': 'USD'
        }
        
        logger.info(f"Initialized DCF model with WACC={wacc}, terminal growth={terminal_growth}, "
                    f"forecast years={forecast_years}, tax rate={tax_rate}")

    def load_historical_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load historical financial data from a file.
        
        Args:
            file_path: Path to the historical data file
            
        Returns:
            DataFrame with historical data
        """
        self.historical_data = load_dataframe(file_path)
        logger.info(f"Loaded historical data from {file_path} with shape {self.historical_data.shape}")
        return self.historical_data
    
    def load_forecast_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load forecasted financial data from a file.
        
        Args:
            file_path: Path to the forecast data file
            
        Returns:
            DataFrame with forecast data
        """
        self.forecast_data = load_dataframe(file_path)
        logger.info(f"Loaded forecast data from {file_path} with shape {self.forecast_data.shape}")
        return self.forecast_data
    
    def set_company_info(self, 
                      name: str = '',
                      ticker: str = '',
                      current_price: Optional[float] = None,
                      shares_outstanding: Optional[float] = None,
                      total_debt: Optional[float] = None,
                      cash_equivalents: Optional[float] = None,
                      currency: str = 'USD') -> None:
        """
        Set company information for the DCF model.
        
        Args:
            name: Company name
            ticker: Stock ticker symbol
            current_price: Current market price of the stock
            shares_outstanding: Number of shares outstanding (in millions)
            total_debt: Total debt (in millions)
            cash_equivalents: Cash and cash equivalents (in millions)
            currency: Currency for financial data
        """
        self.company_info.update({
            'name': name,
            'ticker': ticker,
            'current_price': current_price,
            'shares_outstanding': shares_outstanding,
            'total_debt': total_debt,
            'cash_equivalents': cash_equivalents,
            'currency': currency
        })
        logger.info(f"Set company info for {name} ({ticker})")
    
    def set_model_parameters(self, 
                           wacc: Optional[float] = None,
                           terminal_growth: Optional[float] = None,
                           forecast_years: Optional[int] = None,
                           tax_rate: Optional[float] = None) -> None:
        """
        Update DCF model parameters.
        
        Args:
            wacc: Weighted Average Cost of Capital (discount rate)
            terminal_growth: Long-term growth rate for terminal value
            forecast_years: Number of years to explicitly forecast
            tax_rate: Corporate tax rate
        """
        if wacc is not None:
            self.wacc = wacc
        if terminal_growth is not None:
            self.terminal_growth = terminal_growth
        if forecast_years is not None:
            self.forecast_years = forecast_years
        if tax_rate is not None:
            self.tax_rate = tax_rate
        
        logger.info(f"Updated DCF model parameters: WACC={self.wacc}, terminal growth={self.terminal_growth}, "
                    f"forecast years={self.forecast_years}, tax rate={self.tax_rate}")
    
    def create_manual_forecast(self, 
                             base_year: int,
                             base_revenue: float,
                             base_fcf_margin: float,
                             revenue_growth_rates: Union[float, List[float]],
                             fcf_margin_adjustments: Optional[Union[float, List[float]]] = None) -> pd.DataFrame:
        """
        Create a manual forecast for the DCF model.
        
        Args:
            base_year: Starting year for the forecast
            base_revenue: Base revenue for the forecast
            base_fcf_margin: Base free cash flow margin (FCF/Revenue)
            revenue_growth_rates: Annual revenue growth rates (single value or list for each year)
            fcf_margin_adjustments: Annual FCF margin adjustments (single value or list for each year)
            
        Returns:
            DataFrame with the forecast
        """
        # Convert single values to lists for consistent handling
        if isinstance(revenue_growth_rates, (int, float)):
            revenue_growth_rates = [revenue_growth_rates] * self.forecast_years
        
        if fcf_margin_adjustments is None:
            fcf_margin_adjustments = [0.0] * self.forecast_years
        elif isinstance(fcf_margin_adjustments, (int, float)):
            fcf_margin_adjustments = [fcf_margin_adjustments] * self.forecast_years
        
        # Ensure lists have correct length
        if len(revenue_growth_rates) < self.forecast_years:
            revenue_growth_rates = revenue_growth_rates + [revenue_growth_rates[-1]] * (self.forecast_years - len(revenue_growth_rates))
        
        if len(fcf_margin_adjustments) < self.forecast_years:
            fcf_margin_adjustments = fcf_margin_adjustments + [fcf_margin_adjustments[-1]] * (self.forecast_years - len(fcf_margin_adjustments))
        
        # Create forecast DataFrame
        years = range(base_year, base_year + self.forecast_years + 1)  # +1 for terminal year
        forecast = pd.DataFrame(index=years)
        
        # Calculate revenue forecast
        forecast.loc[base_year, 'revenue'] = base_revenue
        for i, year in enumerate(years[1:], 1):
            growth_rate = revenue_growth_rates[i-1] if i <= len(revenue_growth_rates) else self.terminal_growth
            forecast.loc[year, 'revenue'] = forecast.loc[year-1, 'revenue'] * (1 + growth_rate)
        
        # Calculate FCF forecast
        forecast.loc[base_year, 'fcf_margin'] = base_fcf_margin
        for i, year in enumerate(years[1:], 1):
            adjustment = fcf_margin_adjustments[i-1] if i <= len(fcf_margin_adjustments) else 0
            forecast.loc[year, 'fcf_margin'] = forecast.loc[year-1, 'fcf_margin'] + adjustment
        
        forecast['fcf'] = forecast['revenue'] * forecast['fcf_margin']
        
        # Add growth rates column
        forecast['revenue_growth'] = forecast['revenue'].pct_change().fillna(0)
        
        self.forecast_data = forecast
        logger.info(f"Created manual forecast for {self.forecast_years} years starting from {base_year}")
        return forecast
    
    def load_forecast_from_forecaster(self, 
                                    forecaster: Any, 
                                    base_year: int,
                                    base_revenue: float,
                                    base_fcf_margin: float,
                                    scenario: str = 'base') -> pd.DataFrame:
        """
        Load forecast data from a FinancialForecaster object.
        
        Args:
            forecaster: FinancialForecaster object with forecast
            base_year: Starting year for the forecast
            base_revenue: Base revenue for the forecast
            base_fcf_margin: Base free cash flow margin (FCF/Revenue)
            scenario: Which forecast scenario to use ('base', 'bull', 'bear')
            
        Returns:
            DataFrame with the forecast
        """
        if forecaster.forecast is None:
            raise ValueError("No forecast available in the forecaster. Generate a forecast first.")
        
        # Filter future-only data
        forecast_df = forecaster.forecast[~forecaster.forecast['is_history']] if 'is_history' in forecaster.forecast.columns else forecaster.forecast.copy()
        
        # Get years from the dates
        forecast_df['year'] = forecast_df['ds'].dt.year
        
        # Get the relevant forecast column based on scenario
        if scenario == 'base':
            value_col = 'yhat'
        elif scenario == 'bull':
            value_col = 'scenario_bull' if 'scenario_bull' in forecast_df.columns else 'yhat_upper'
        elif scenario == 'bear':
            value_col = 'scenario_bear' if 'scenario_bear' in forecast_df.columns else 'yhat_lower'
        else:
            raise ValueError(f"Unsupported scenario: {scenario}")
        
        # Create a new forecast DataFrame
        years = range(base_year, base_year + self.forecast_years + 1)  # +1 for terminal year
        forecast = pd.DataFrame(index=years)
        
        # Get annual growth rates from the forecast
        # This assumes the forecaster provides a revenue growth forecast
        growth_rates = []
        for i, year in enumerate(forecast_df['year'].unique()):
            if i == 0:
                growth_rate = forecast_df[forecast_df['year'] == year][value_col].mean() / base_revenue - 1
            else:
                prev_year = forecast_df['year'].unique()[i-1]
                curr_value = forecast_df[forecast_df['year'] == year][value_col].mean()
                prev_value = forecast_df[forecast_df['year'] == prev_year][value_col].mean()
                growth_rate = curr_value / prev_value - 1
            growth_rates.append(growth_rate)
        
        # If we don't have enough years in the forecast, extend it
        if len(growth_rates) < self.forecast_years:
            last_growth = growth_rates[-1]
            decay_factor = 0.8  # Decay the growth rate towards terminal growth
            for _ in range(self.forecast_years - len(growth_rates)):
                next_growth = last_growth * decay_factor + self.terminal_growth * (1 - decay_factor)
                growth_rates.append(next_growth)
                last_growth = next_growth
        
        # Calculate revenue forecast
        forecast.loc[base_year, 'revenue'] = base_revenue
        for i, year in enumerate(years[1:self.forecast_years+1], 1):
            forecast.loc[year, 'revenue'] = forecast.loc[year-1, 'revenue'] * (1 + growth_rates[i-1])
        
        # Terminal year
        forecast.loc[years[-1], 'revenue'] = forecast.loc[years[-2], 'revenue'] * (1 + self.terminal_growth)
        
        # Calculate FCF forecast
        forecast['fcf_margin'] = base_fcf_margin
        forecast['fcf'] = forecast['revenue'] * forecast['fcf_margin']
        
        # Add growth rates column
        forecast['revenue_growth'] = forecast['revenue'].pct_change().fillna(0)
        
        self.forecast_data = forecast
        logger.info(f"Loaded forecast from forecaster for {self.forecast_years} years starting from {base_year}")
        return forecast
    
    def calculate_dcf_valuation(self, 
                              include_terminal_value: bool = True,
                              save_results: bool = True) -> pd.DataFrame:
        """
        Calculate the DCF valuation using the forecast data.
        
        Args:
            include_terminal_value: Whether to include terminal value in the calculation
            save_results: Whether to save valuation results in the object
            
        Returns:
            DataFrame with DCF valuation results
        """
        if self.forecast_data is None:
            raise ValueError("No forecast data available. Load or create a forecast first.")
        
        # Extract forecast years
        forecast_years = self.forecast_data.index.to_list()[:-1]  # Exclude terminal year
        
        # Create valuation DataFrame
        valuation = pd.DataFrame(index=forecast_years)
        
        # Copy Free Cash Flow from forecast
        valuation['fcf'] = self.forecast_data.loc[forecast_years, 'fcf']
        
        # Calculate discount factors
        valuation['discount_factor'] = [1 / (1 + self.wacc) ** (t + 1) for t in range(len(forecast_years))]
        
        # Calculate discounted FCF
        valuation['discounted_fcf'] = valuation['fcf'] * valuation['discount_factor']
        
        # Calculate Terminal Value
        if include_terminal_value:
            terminal_year = forecast_years[-1]
            next_year_fcf = self.forecast_data.loc[terminal_year + 1, 'fcf']
            
            # Gordon Growth Model
            terminal_value = next_year_fcf / (self.wacc - self.terminal_growth)
            
            # Discount terminal value to present value
            discounted_terminal_value = terminal_value * valuation.loc[terminal_year, 'discount_factor']
            
            # Add terminal value to valuation
            valuation.loc[terminal_year, 'terminal_value'] = terminal_value
            valuation.loc[terminal_year, 'discounted_terminal_value'] = discounted_terminal_value
        else:
            terminal_value = 0
            discounted_terminal_value = 0
        
        # Calculate Enterprise Value
        enterprise_value = valuation['discounted_fcf'].sum() + discounted_terminal_value
        
        # Calculate Equity Value and Share Price
        equity_value = None
        share_price = None
        upside_potential = None
        
        # Only calculate if company info is provided
        if (self.company_info['total_debt'] is not None and 
            self.company_info['cash_equivalents'] is not None and 
            self.company_info['shares_outstanding'] is not None):
            
            # Equity Value = Enterprise Value - Net Debt
            net_debt = self.company_info['total_debt'] - self.company_info['cash_equivalents']
            equity_value = enterprise_value - net_debt
            
            # Share Price = Equity Value / Shares Outstanding
            share_price = equity_value / self.company_info['shares_outstanding']
            
            # Upside potential
            if self.company_info['current_price'] is not None and self.company_info['current_price'] > 0:
                upside_potential = (share_price / self.company_info['current_price'] - 1) * 100
        
        # Create a summary dictionary
        summary = {
            'enterprise_value': enterprise_value,
            'terminal_value': terminal_value,
            'discounted_terminal_value': discounted_terminal_value,
            'net_debt': net_debt if equity_value is not None else None,
            'equity_value': equity_value,
            'share_price': share_price,
            'current_price': self.company_info['current_price'],
            'upside_potential': upside_potential,
            'wacc': self.wacc,
            'terminal_growth': self.terminal_growth,
            'forecast_years': self.forecast_years,
            'terminal_value_pct': (discounted_terminal_value / enterprise_value) * 100 if enterprise_value > 0 else None
        }
        
        # Add summary to valuation
        for key, value in summary.items():
            valuation.loc['summary', key] = value
        
        if save_results:
            self.valuation_data = valuation
            
        logger.info(f"Calculated DCF valuation: Enterprise Value = {enterprise_value:.2f}, "
                   f"Share Price = {share_price:.2f} {self.company_info['currency'] if share_price else ''}")
        return valuation
    
    def run_sensitivity_analysis(self, 
                               wacc_range: Tuple[float, float, float] = (0.06, 0.14, 0.01),
                               growth_range: Tuple[float, float, float] = (0.01, 0.05, 0.005)) -> pd.DataFrame:
        """
        Run sensitivity analysis on WACC and terminal growth rate.
        
        Args:
            wacc_range: Tuple of (min, max, step) for WACC values
            growth_range: Tuple of (min, max, step) for terminal growth values
            
        Returns:
            DataFrame with sensitivity analysis results (share prices)
        """
        if self.forecast_data is None:
            raise ValueError("No forecast data available. Load or create a forecast first.")
        
        # Generate ranges
        wacc_values = np.arange(wacc_range[0], wacc_range[1] + wacc_range[2], wacc_range[2])
        growth_values = np.arange(growth_range[0], growth_range[1] + growth_range[2], growth_range[2])
        
        # Create results DataFrame
        sensitivity = pd.DataFrame(index=wacc_values, columns=growth_values)
        sensitivity.index.name = 'wacc'
        sensitivity.columns.name = 'terminal_growth'
        
        # Store original parameters
        original_wacc = self.wacc
        original_growth = self.terminal_growth
        
        # Run sensitivity analysis
        for wacc in wacc_values:
            for growth in growth_values:
                self.set_model_parameters(wacc=wacc, terminal_growth=growth)
                valuation = self.calculate_dcf_valuation(save_results=False)
                share_price = valuation.loc['summary', 'share_price']
                sensitivity.loc[wacc, growth] = share_price
        
        # Restore original parameters
        self.set_model_parameters(wacc=original_wacc, terminal_growth=original_growth)
        
        logger.info(f"Completed sensitivity analysis with WACC range {wacc_range} and growth range {growth_range}")
        return sensitivity
    
    def run_scenario_analysis(self, 
                            base_fcf_margin: float,
                            bull_scenario: Dict[str, Any],
                            bear_scenario: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
        """
        Run scenario analysis (base, bull, bear) on the forecast.
        
        Args:
            base_fcf_margin: Base FCF margin for all scenarios
            bull_scenario: Dict with bull scenario parameters
            bear_scenario: Dict with bear scenario parameters
            
        Returns:
            Dictionary with scenario valuations
        """
        if self.forecast_data is None:
            raise ValueError("No forecast data available. Load or create a forecast first.")
        
        # Store original forecast
        original_forecast = self.forecast_data.copy()
        
        # Result dictionary
        scenario_results = {}
        
        # Calculate base scenario (current forecast)
        base_valuation = self.calculate_dcf_valuation()
        scenario_results['base'] = base_valuation
        
        # Bull scenario
        bull_growth_rates = bull_scenario.get('revenue_growth_rates')
        bull_fcf_margin_adjustments = bull_scenario.get('fcf_margin_adjustments', 0)
        
        if bull_growth_rates:
            base_year = self.forecast_data.index[0]
            base_revenue = self.forecast_data.loc[base_year, 'revenue']
            
            self.create_manual_forecast(
                base_year=base_year,
                base_revenue=base_revenue,
                base_fcf_margin=base_fcf_margin,
                revenue_growth_rates=bull_growth_rates,
                fcf_margin_adjustments=bull_fcf_margin_adjustments
            )
            
            bull_valuation = self.calculate_dcf_valuation()
            scenario_results['bull'] = bull_valuation
        
        # Bear scenario
        bear_growth_rates = bear_scenario.get('revenue_growth_rates')
        bear_fcf_margin_adjustments = bear_scenario.get('fcf_margin_adjustments', 0)
        
        if bear_growth_rates:
            base_year = self.forecast_data.index[0]
            base_revenue = self.forecast_data.loc[base_year, 'revenue']
            
            self.create_manual_forecast(
                base_year=base_year,
                base_revenue=base_revenue,
                base_fcf_margin=base_fcf_margin,
                revenue_growth_rates=bear_growth_rates,
                fcf_margin_adjustments=bear_fcf_margin_adjustments
            )
            
            bear_valuation = self.calculate_dcf_valuation()
            scenario_results['bear'] = bear_valuation
        
        # Restore original forecast
        self.forecast_data = original_forecast
        
        # Calculate scenario summary
        summary = {}
        for scenario, valuation in scenario_results.items():
            share_price = valuation.loc['summary', 'share_price']
            upside = valuation.loc['summary', 'upside_potential']
            summary[f'{scenario}_share_price'] = share_price
            summary[f'{scenario}_upside'] = upside
        
        # Add scenario probability weighting if provided
        bull_prob = bull_scenario.get('probability', 0.25)
        base_prob = 1.0 - bull_prob - bear_scenario.get('probability', 0.25)
        bear_prob = bear_scenario.get('probability', 0.25)
        
        if 'bull' in scenario_results and 'bear' in scenario_results:
            weighted_price = (
                summary['bull_share_price'] * bull_prob +
                summary['base_share_price'] * base_prob +
                summary['bear_share_price'] * bear_prob
            )
            
            summary['probability_weighted_price'] = weighted_price
            
            if self.company_info['current_price'] is not None and self.company_info['current_price'] > 0:
                summary['probability_weighted_upside'] = (weighted_price / self.company_info['current_price'] - 1) * 100
        
        scenario_results['summary'] = summary
        
        logger.info("Completed scenario analysis")
        logger.info(f"Base share price: {summary['base_share_price']:.2f}")
        if 'bull_share_price' in summary:
            logger.info(f"Bull share price: {summary['bull_share_price']:.2f}")
        if 'bear_share_price' in summary:
            logger.info(f"Bear share price: {summary['bear_share_price']:.2f}")
        if 'probability_weighted_price' in summary:
            logger.info(f"Probability-weighted price: {summary['probability_weighted_price']:.2f}")
        
        return scenario_results
    
    def get_valuation_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the DCF valuation.
        
        Returns:
            Dictionary with valuation summary
        """
        if self.valuation_data is None:
            raise ValueError("No valuation data available. Calculate DCF valuation first.")
        
        # Extract summary row
        summary = self.valuation_data.loc['summary'].to_dict()
        
        # Add company info
        summary.update({
            'company_name': self.company_info['name'],
            'ticker': self.company_info['ticker'],
            'currency': self.company_info['currency']
        })
        
        # Calculate valuation metrics
        if self.company_info['current_price'] is not None and summary['share_price'] is not None:
            summary['price_to_value_ratio'] = self.company_info['current_price'] / summary['share_price']
        
        return summary
    
    def save_results(self, file_path: Union[str, Path]) -> None:
        """
        Save valuation results to a file.
        
        Args:
            file_path: Path to save the results
        """
        if self.valuation_data is None:
            raise ValueError("No valuation data available. Calculate DCF valuation first.")
        
        file_path = Path(file_path)
        ensure_dir_exists(file_path.parent)
        
        # Create a dictionary with all results
        results = {
            'company_info': self.company_info,
            'model_parameters': {
                'wacc': self.wacc,
                'terminal_growth': self.terminal_growth,
                'forecast_years': self.forecast_years,
                'tax_rate': self.tax_rate
            },
            'forecast': self.forecast_data.to_dict() if self.forecast_data is not None else None,
            'valuation': self.valuation_data.to_dict() if self.valuation_data is not None else None,
            'summary': self.get_valuation_summary() if self.valuation_data is not None else None
        }
        
        # Save to JSON or Excel based on extension
        if file_path.suffix.lower() == '.json':
            import json
            with open(file_path, 'w', encoding='utf-8') as f:
                # Convert NaN and other non-serializable values
                import numpy as np
                
                def convert_for_json(obj):
                    if isinstance(obj, (np.integer, np.floating, np.bool_)):
                        return obj.item()
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif pd.isna(obj):
                        return None
                    else:
                        return obj
                
                json.dump(results, f, default=convert_for_json, indent=4)
        else:
            # Save to Excel
            with pd.ExcelWriter(file_path) as writer:
                # Convert each component to DataFrame
                pd.DataFrame([results['company_info']]).T.reset_index().rename(
                    columns={'index': 'Parameter', 0: 'Value'}).to_excel(writer, sheet_name='Company Info', index=False)
                
                pd.DataFrame([results['model_parameters']]).T.reset_index().rename(
                    columns={'index': 'Parameter', 0: 'Value'}).to_excel(writer, sheet_name='Model Parameters', index=False)
                
                if self.forecast_data is not None:
                    self.forecast_data.to_excel(writer, sheet_name='Forecast')
                
                if self.valuation_data is not None:
                    self.valuation_data.to_excel(writer, sheet_name='Valuation')
                    
                    # Also add summary as a separate sheet
                    summary_df = pd.DataFrame([results['summary']]).T.reset_index().rename(
                        columns={'index': 'Metric', 0: 'Value'})
                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        logger.info(f"Saved DCF valuation results to {file_path}")


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="DCF Valuation Model")
    parser.add_argument("--forecast", "-f", help="Path to forecast data file")
    parser.add_argument("--wacc", type=float, default=DEFAULT_WACC, help="Weighted Average Cost of Capital")
    parser.add_argument("--growth", type=float, default=DEFAULT_TERMINAL_GROWTH, help="Terminal growth rate")
    parser.add_argument("--years", type=int, default=DEFAULT_FORECAST_YEARS, help="Forecast years")
    parser.add_argument("--output", "-o", help="Output file for valuation results")
    parser.add_argument("--company", "-c", help="Company name")
    parser.add_argument("--ticker", "-t", help="Stock ticker")
    parser.add_argument("--price", type=float, help="Current stock price")
    parser.add_argument("--shares", type=float, help="Shares outstanding (in millions)")
    parser.add_argument("--debt", type=float, help="Total debt (in millions)")
    parser.add_argument("--cash", type=float, help="Cash and equivalents (in millions)")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Initialize DCF model
        dcf = DCFModel(
            wacc=args.wacc,
            terminal_growth=args.growth,
            forecast_years=args.years
        )
        
        # Set company information if provided
        if args.company or args.ticker or args.price or args.shares or args.debt or args.cash:
            dcf.set_company_info(
                name=args.company or '',
                ticker=args.ticker or '',
                current_price=args.price,
                shares_outstanding=args.shares,
                total_debt=args.debt,
                cash_equivalents=args.cash
            )
        
        # Load forecast data if provided
        if args.forecast:
            dcf.load_forecast_data(args.forecast)
            
            # Calculate DCF valuation
            valuation = dcf.calculate_dcf_valuation()
            
            # Print valuation summary
            summary = dcf.get_valuation_summary()
            print("\nDCF Valuation Summary:")
            print(f"  Company: {summary['company_name']} ({summary['ticker']})")
            print(f"  Enterprise Value: {summary['enterprise_value']:.2f} million {summary['currency']}")
            print(f"  Equity Value: {summary['equity_value']:.2f} million {summary['currency']}")
            print(f"  Share Price: {summary['share_price']:.2f} {summary['currency']}")
            
            if summary['current_price'] is not None:
                print(f"  Current Price: {summary['current_price']:.2f} {summary['currency']}")
                print(f"  Upside Potential: {summary['upside_potential']:.2f}%")
            
            # Save results if output file is provided
            if args.output:
                dcf.save_results(args.output)
                print(f"\nValuation results saved to {args.output}")
        
    except Exception as e:
        print(f"Error: {e}")