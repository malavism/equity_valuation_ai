"""
Streamlit dashboard for the AI-Powered Equity Valuation tool.
"""

import os
import logging
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import yfinance as yf
from datetime import datetime, timedelta
import io
import tempfile
from dotenv import load_dotenv

# Import local modules
from src.nlp_parser import SECFilingParser
from src.summarizer import DocumentSummarizer
from src.preprocessor import FinancialDataPreprocessor
from src.forecaster import FinancialForecaster
from src.dcf_model import DCFModel
from src.utils import ensure_dir_exists

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
APP_TITLE = "AI-Powered Equity Valuation Dashboard"
TEMP_DIR = Path("./temp")
ensure_dir_exists(TEMP_DIR)

# Session state initialization
if 'extracted_sections' not in st.session_state:
    st.session_state.extracted_sections = {}
if 'summary' not in st.session_state:
    st.session_state.summary = {}
if 'financial_data' not in st.session_state:
    st.session_state.financial_data = None
if 'forecast_data' not in st.session_state:
    st.session_state.forecast_data = None
if 'valuation_data' not in st.session_state:
    st.session_state.valuation_data = None
if 'company_info' not in st.session_state:
    st.session_state.company_info = {
        'name': '',
        'ticker': '',
        'current_price': None,
        'shares_outstanding': None,
        'total_debt': None,
        'cash_equivalents': None
    }

# Function to fetch company data from Yahoo Finance
def fetch_company_data(ticker):
    """Fetch company data from Yahoo Finance."""
    try:
        company = yf.Ticker(ticker)
        info = company.info
        
        # Get financials
        income_stmt = company.income_stmt
        balance_sheet = company.balance_sheet
        cash_flow = company.cashflow
        
        # Extract key metrics
        company_info = {
            'name': info.get('longName', ticker),
            'ticker': ticker,
            'current_price': info.get('currentPrice', info.get('regularMarketPrice')),
            'shares_outstanding': info.get('sharesOutstanding', 0) / 1e6,  # Convert to millions
            'total_debt': (balance_sheet.loc['Total Debt', :].iloc[-1] if 'Total Debt' in balance_sheet.index else 0) / 1e6,
            'cash_equivalents': (balance_sheet.loc['Cash And Cash Equivalents', :].iloc[-1] 
                               if 'Cash And Cash Equivalents' in balance_sheet.index else 0) / 1e6
        }
        
        # Get historical revenue and cash flow data
        financials = pd.DataFrame()
        
        # Extract yearly revenue
        if 'Total Revenue' in income_stmt.index:
            financials['revenue'] = income_stmt.loc['Total Revenue', :]
        
        # Extract operating cash flow
        if 'Operating Cash Flow' in cash_flow.index:
            financials['operating_cash_flow'] = cash_flow.loc['Operating Cash Flow', :]
        
        # Extract capital expenditures
        if 'Capital Expenditure' in cash_flow.index:
            financials['capital_expenditure'] = cash_flow.loc['Capital Expenditure', :]
            # Calculate free cash flow
            financials['free_cash_flow'] = financials['operating_cash_flow'] + financials['capital_expenditure']
        
        # Reset index to have dates as a column
        financials = financials.T.reset_index()
        financials.columns = ['date'] + list(financials.columns[1:])
        
        # Convert data to millions
        for col in financials.columns:
            if col != 'date':
                financials[col] = financials[col] / 1e6
        
        # Add FCF margin
        if 'free_cash_flow' in financials.columns and 'revenue' in financials.columns:
            financials['fcf_margin'] = financials['free_cash_flow'] / financials['revenue']
        
        return company_info, financials
    
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {str(e)}")
        logger.error(f"Error fetching data for {ticker}: {str(e)}")
        return None, None

# Function to process uploaded financial data
def process_uploaded_financial_data(uploaded_file):
    """Process uploaded financial data file."""
    try:
        # Read the uploaded file
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Unsupported file format. Please upload a CSV or Excel file.")
            return None
        
        # Basic validation
        required_columns = ['date']
        if not all(col in df.columns for col in required_columns):
            st.error("The uploaded file must contain a 'date' column.")
            return None
        
        # Convert date to datetime format
        df['date'] = pd.to_datetime(df['date'])
        
        # Check for financial data columns
        financial_columns = ['revenue', 'operating_cash_flow', 'capital_expenditure', 'free_cash_flow', 'fcf_margin']
        found_columns = [col for col in financial_columns if col in df.columns]
        
        if len(found_columns) == 0:
            st.error("The uploaded file must contain at least one financial data column (revenue, operating_cash_flow, capital_expenditure, free_cash_flow, or fcf_margin).")
            return None
        
        # Calculate free cash flow if not provided but components are available
        if 'free_cash_flow' not in found_columns and 'operating_cash_flow' in found_columns and 'capital_expenditure' in found_columns:
            df['free_cash_flow'] = df['operating_cash_flow'] + df['capital_expenditure']
            found_columns.append('free_cash_flow')
        
        # Calculate FCF margin if not provided but components are available
        if 'fcf_margin' not in found_columns and 'free_cash_flow' in found_columns and 'revenue' in found_columns:
            df['fcf_margin'] = df['free_cash_flow'] / df['revenue']
            found_columns.append('fcf_margin')
        
        st.success(f"Financial data loaded successfully with columns: {', '.join(found_columns)}")
        return df
        
    except Exception as e:
        st.error(f"Error processing uploaded file: {str(e)}")
        logger.error(f"Error processing uploaded file: {str(e)}")
        return None

# Function to extract sections from uploaded filing
def extract_filing_sections(uploaded_file):
    """Extract and summarize sections from the uploaded SEC filing."""
    try:
        # Save the uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf', dir=TEMP_DIR) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            file_path = tmp_file.name
        
        # Extract sections using SECFilingParser
        parser = SECFilingParser(file_path)
        sections = parser.extract_all_sections()
        
        # Remove the temp file
        os.unlink(file_path)
        
        return sections
        
    except Exception as e:
        st.error(f"Error extracting filing sections: {str(e)}")
        logger.error(f"Error extracting filing sections: {str(e)}")
        return {}

# Function to summarize extracted section
def summarize_section(section_text, section_type="md_and_a"):
    """Summarize the extracted section using the DocumentSummarizer."""
    try:
        summarizer = DocumentSummarizer()
        summary = summarizer.summarize_text(section_text, document_type=section_type)
        
        # Also analyze sentiment
        sentiment = summarizer.summarize_sentiment(section_text)
        
        return {
            'summary': summary,
            'sentiment': sentiment
        }
        
    except Exception as e:
        st.error(f"Error summarizing section: {str(e)}")
        logger.error(f"Error summarizing section: {str(e)}")
        return {'summary': "", 'sentiment': {}}

# Function to preprocess financial data
def preprocess_financial_data(df):
    """Clean and preprocess financial data."""
    try:
        preprocessor = FinancialDataPreprocessor(df)
        
        # Handle missing values
        preprocessor.handle_missing_values(method="ffill")
        
        # Handle outliers
        preprocessor.handle_outliers(method="iqr", action="cap")
        
        # Sort by date (ensuring chronological order)
        preprocessed_data = preprocessor.data.sort_values('date')
        
        return preprocessed_data
        
    except Exception as e:
        st.error(f"Error preprocessing data: {str(e)}")
        logger.error(f"Error preprocessing data: {str(e)}")
        return df

# Function to forecast financial metrics
def forecast_financial_metrics(df, metric_column, periods=5, freq='Y'):
    """Forecast financial metrics using Prophet."""
    try:
        # Initialize forecaster
        forecaster = FinancialForecaster(
            data=df,
            date_column='date',
            target_column=metric_column,
            model_type='prophet'
        )
        
        # Train model
        forecaster.train_prophet(
            seasonality_mode='multiplicative',
            yearly_seasonality=True
        )
        
        # Generate forecast with scenarios
        forecast = forecaster.forecast(
            periods=periods,
            freq=freq,
            scenarios=True
        )
        
        return forecast, forecaster
        
    except Exception as e:
        st.error(f"Error forecasting {metric_column}: {str(e)}")
        logger.error(f"Error forecasting {metric_column}: {str(e)}")
        return None, None

# Function to calculate DCF valuation
def calculate_dcf_valuation(financial_data, revenue_forecast, company_info, 
                           wacc=0.08, terminal_growth=0.025, forecast_years=5):
    """Calculate DCF valuation using the DCF model."""
    try:
        # Initialize DCF model
        dcf = DCFModel(
            wacc=wacc,
            terminal_growth=terminal_growth,
            forecast_years=forecast_years
        )
        
        # Set company information
        dcf.set_company_info(
            name=company_info['name'],
            ticker=company_info['ticker'],
            current_price=company_info['current_price'],
            shares_outstanding=company_info['shares_outstanding'],
            total_debt=company_info['total_debt'],
            cash_equivalents=company_info['cash_equivalents']
        )
        
        # Prepare data for manual forecast
        # Get base year (most recent year in financial data)
        financial_data['year'] = pd.DatetimeIndex(financial_data['date']).year
        latest_year_data = financial_data.sort_values('date').drop_duplicates('year', keep='last')
        
        base_year = latest_year_data['year'].max()
        base_revenue = latest_year_data.loc[latest_year_data['year'] == base_year, 'revenue'].values[0]
        
        # Calculate average FCF margin from historical data
        if 'fcf_margin' in latest_year_data.columns:
            # Use the latest year's FCF margin
            base_fcf_margin = latest_year_data.loc[latest_year_data['year'] == base_year, 'fcf_margin'].values[0]
        elif 'free_cash_flow' in latest_year_data.columns and 'revenue' in latest_year_data.columns:
            # Calculate FCF margin from the latest year's FCF and revenue
            base_fcf_margin = (latest_year_data.loc[latest_year_data['year'] == base_year, 'free_cash_flow'].values[0] / 
                            latest_year_data.loc[latest_year_data['year'] == base_year, 'revenue'].values[0])
        else:
            # Use a default FCF margin
            base_fcf_margin = 0.15  # 15% of revenue as FCF
            st.warning("Free Cash Flow data not found. Using a default 15% FCF margin for projections.")
        
        # Extract revenue growth rates from the forecast
        revenue_forecast_filtered = revenue_forecast[~revenue_forecast['is_history']]
        
        # Get growth rates year by year
        growth_rates = []
        for year in range(forecast_years):
            year_data = revenue_forecast_filtered.iloc[[year]] if year < len(revenue_forecast_filtered) else None
            
            if year_data is not None and not year_data.empty:
                if year == 0:
                    # First year growth from base revenue
                    growth_rate = year_data['yhat'].values[0] / base_revenue - 1
                else:
                    # Subsequent years growth from previous year
                    prev_year_data = revenue_forecast_filtered.iloc[[year-1]]
                    growth_rate = year_data['yhat'].values[0] / prev_year_data['yhat'].values[0] - 1
            else:
                # If forecast doesn't have enough years, use terminal growth
                growth_rate = terminal_growth
            
            growth_rates.append(growth_rate)
        
        # Create forecast
        dcf.create_manual_forecast(
            base_year=base_year,
            base_revenue=base_revenue,
            base_fcf_margin=base_fcf_margin,
            revenue_growth_rates=growth_rates
        )
        
        # Calculate DCF valuation
        valuation = dcf.calculate_dcf_valuation()
        
        # Run sensitivity analysis
        sensitivity = dcf.run_sensitivity_analysis(
            wacc_range=(wacc-0.03, wacc+0.03, 0.01),
            growth_range=(terminal_growth-0.015, terminal_growth+0.015, 0.005)
        )
        
        # Get valuation summary
        summary = dcf.get_valuation_summary()
        
        return valuation, sensitivity, summary, dcf
        
    except Exception as e:
        st.error(f"Error calculating DCF valuation: {str(e)}")
        logger.error(f"Error calculating DCF valuation: {str(e)}")
        return None, None, None, None

# Streamlit UI
def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", 
                          ["Home", "Filing Analysis", "Financial Data", "Forecasting", "DCF Valuation", "Summary Report"])
    
    # Header
    st.title(APP_TITLE)
    
    # Home page
    if page == "Home":
        st.header("Welcome to the AI-Powered Equity Valuation Dashboard")
        
        st.markdown("""
        This tool helps you analyze company filings, forecast financial metrics, and calculate intrinsic value using:
        
        1. **NLP Analysis**: Extract and summarize management discussion sections from 10-K/10-Q filings
        2. **Financial Forecasting**: Project future financial performance with AI
        3. **DCF Valuation**: Calculate intrinsic value based on forecasted cash flows
        
        ### Getting Started
        
        1. Use the navigation panel on the left to move between sections
        2. Start by uploading a company filing in the "Filing Analysis" section or enter ticker in "Financial Data"
        3. Review the financial data, generate forecasts, and calculate DCF valuation
        4. View the complete analysis in the "Summary Report" section
        
        ### How It Works
        
        - The tool uses **OpenAI's GPT** to generate plain-language summaries of financial disclosures
        - **Prophet** or **XGBoost** forecasting models to predict future financial performance
        - **Discounted Cash Flow (DCF)** modeling to calculate intrinsic value
        """)
        
        # Example companies
        st.subheader("Try with example companies")
        example_companies = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
        selected_example = st.selectbox("Select an example company", example_companies)
        
        if st.button("Load Example Company"):
            with st.spinner(f"Loading data for {selected_example}..."):
                company_info, financials = fetch_company_data(selected_example)
                
                if company_info and not financials.empty:
                    # Save to session state
                    st.session_state.company_info = company_info
                    st.session_state.financial_data = financials
                    
                    st.success(f"Loaded data for {company_info['name']} ({selected_example})")
                    st.info("Navigate to the 'Financial Data' section to view the data.")
    
    # Filing Analysis page
    elif page == "Filing Analysis":
        st.header("10-K/10-Q Filing Analysis")
        
        # Upload filing
        uploaded_file = st.file_uploader("Upload a 10-K or 10-Q filing (PDF format)", type="pdf")
        
        if uploaded_file:
            with st.spinner("Extracting sections from the filing..."):
                sections = extract_filing_sections(uploaded_file)
                st.session_state.extracted_sections = sections
            
            if sections:
                st.success("Successfully extracted sections from the filing.")
                
                # Display extracted sections
                if 'md_and_a' in sections and sections['md_and_a']:
                    st.subheader("Management Discussion & Analysis")
                    
                    if st.button("Generate Summary"):
                        with st.spinner("Generating summary using AI..."):
                            summary_result = summarize_section(sections['md_and_a'], "md_and_a")
                            st.session_state.summary = summary_result
                    
                    # Display summary if available
                    if st.session_state.summary and 'summary' in st.session_state.summary:
                        st.markdown("### Summary")
                        st.markdown(st.session_state.summary['summary'])
                        
                        # Display sentiment if available
                        if 'sentiment' in st.session_state.summary and st.session_state.summary['sentiment']:
                            sentiment_data = st.session_state.summary['sentiment']
                            
                            st.markdown("### Sentiment Analysis")
                            cols = st.columns(2)
                            
                            with cols[0]:
                                st.metric("Overall Sentiment", sentiment_data.get('sentiment', 'Unknown'))
                                st.metric("Management Confidence", sentiment_data.get('confidence', 'Unknown'))
                            
                            with cols[1]:
                                if 'positive_points' in sentiment_data:
                                    st.markdown("**Key Positive Points:**")
                                    for point in sentiment_data['positive_points']:
                                        st.markdown(f"- {point}")
                                
                                if 'negative_points' in sentiment_data:
                                    st.markdown("**Key Concerns:**")
                                    for point in sentiment_data['negative_points']:
                                        st.markdown(f"- {point}")
                    
                    # Show the raw MD&A text in an expandable section
                    with st.expander("View Raw MD&A Text"):
                        st.text_area("MD&A Section", sections['md_and_a'], height=300)
                
                # Display risk factors if available
                if 'risk_factors' in sections and sections['risk_factors']:
                    with st.expander("View Risk Factors"):
                        if st.button("Summarize Risk Factors"):
                            with st.spinner("Generating risk factors summary..."):
                                risk_summary = summarize_section(sections['risk_factors'], "risk_factors")
                                st.markdown(risk_summary['summary'])
                        
                        st.text_area("Risk Factors Section", sections['risk_factors'], height=300)
    
    # Financial Data page
    elif page == "Financial Data":
        st.header("Financial Data")
        
        # Company ticker input
        ticker_col, fetch_col = st.columns([3, 1])
        with ticker_col:
            ticker = st.text_input("Enter company ticker symbol", 
                                value=st.session_state.company_info.get('ticker', ''))
        
        with fetch_col:
            fetch_button = st.button("Fetch Data")
        
        if fetch_button and ticker:
            with st.spinner(f"Fetching data for {ticker}..."):
                company_info, financials = fetch_company_data(ticker)
                
                if company_info and not financials.empty:
                    # Save to session state
                    st.session_state.company_info = company_info
                    st.session_state.financial_data = financials
                    
                    st.success(f"Successfully fetched data for {company_info['name']} ({ticker})")
        
        # Upload custom financial data
        st.subheader("Or upload your own financial data")
        uploaded_financial_file = st.file_uploader(
            "Upload financial data (CSV or Excel with columns: date, revenue, free_cash_flow, etc.)", 
            type=["csv", "xlsx", "xls"]
        )
        
        if uploaded_financial_file:
            with st.spinner("Processing uploaded financial data..."):
                financial_data = process_uploaded_financial_data(uploaded_financial_file)
                
                if financial_data is not None:
                    st.session_state.financial_data = financial_data
                    st.success("Successfully loaded custom financial data.")
        
        # Display and edit company information
        st.subheader("Company Information")
        if st.session_state.company_info:
            company_info = st.session_state.company_info
            
            cols = st.columns(3)
            with cols[0]:
                company_name = st.text_input("Company Name", value=company_info.get('name', ''))
            with cols[1]:
                company_ticker = st.text_input("Ticker", value=company_info.get('ticker', ''))
            with cols[2]:
                company_price = st.number_input("Current Price", 
                                            value=float(company_info.get('current_price', 0)) if company_info.get('current_price') else 0.0,
                                            format="%.2f")
            
            cols = st.columns(3)
            with cols[0]:
                shares_outstanding = st.number_input("Shares Outstanding (millions)", 
                                                  value=float(company_info.get('shares_outstanding', 0)) if company_info.get('shares_outstanding') else 0.0,
                                                  format="%.2f")
            with cols[1]:
                total_debt = st.number_input("Total Debt (millions)", 
                                          value=float(company_info.get('total_debt', 0)) if company_info.get('total_debt') else 0.0,
                                          format="%.2f")
            with cols[2]:
                cash_equivalents = st.number_input("Cash Equivalents (millions)", 
                                                value=float(company_info.get('cash_equivalents', 0)) if company_info.get('cash_equivalents') else 0.0,
                                                format="%.2f")
            
            if st.button("Update Company Information"):
                st.session_state.company_info = {
                    'name': company_name,
                    'ticker': company_ticker,
                    'current_price': company_price,
                    'shares_outstanding': shares_outstanding,
                    'total_debt': total_debt,
                    'cash_equivalents': cash_equivalents
                }
                st.success("Company information updated.")
        else:
            st.info("No company information loaded. Either fetch data using a ticker or enter manually.")
        
        # Display financial data
        st.subheader("Financial Data")
        if st.session_state.financial_data is not None:
            financial_data = st.session_state.financial_data
            
            # Extract yearly data for display
            if 'year' not in financial_data.columns and 'date' in financial_data.columns:
                financial_data['year'] = pd.DatetimeIndex(financial_data['date']).year
            
            yearly_data = financial_data.copy()
            if 'year' in yearly_data.columns:
                yearly_data = yearly_data.groupby('year').last().reset_index()
            
            # Display the data
            st.dataframe(yearly_data)
            
            # Plot key metrics
            st.subheader("Key Financial Metrics")
            plot_metrics = []
            
            for col in ['revenue', 'operating_cash_flow', 'free_cash_flow']:
                if col in yearly_data.columns:
                    plot_metrics.append(col)
            
            if plot_metrics:
                # Prepare data for plotting
                plot_data = yearly_data.melt(id_vars=['year'], value_vars=plot_metrics, 
                                          var_name='Metric', value_name='Value (millions)')
                
                # Create plot
                fig = px.line(plot_data, x='year', y='Value (millions)', color='Metric',
                            title="Historical Financial Performance",
                            markers=True, line_shape='linear')
                
                fig.update_layout(xaxis_title="Year", yaxis_title="Value (millions)",
                                legend_title="Metric", hovermode="x unified")
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Display FCF margin if available
                if 'fcf_margin' in yearly_data.columns:
                    fig = px.line(yearly_data, x='year', y='fcf_margin',
                                title="Historical FCF Margin",
                                markers=True, line_shape='linear')
                    
                    fig.update_layout(xaxis_title="Year", yaxis_title="FCF Margin",
                                    hovermode="x unified",
                                    yaxis_tickformat=".1%")
                    
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No financial data loaded yet. Fetch data using a ticker or upload your own data.")
    
    # Forecasting page
    elif page == "Forecasting":
        st.header("Financial Forecasting")
        
        if st.session_state.financial_data is None:
            st.warning("No financial data available. Please load financial data in the 'Financial Data' section first.")
        else:
            # Preprocess the data
            financial_data = preprocess_financial_data(st.session_state.financial_data)
            
            # Forecasting options
            st.subheader("Forecasting Options")
            
            # Check what metrics are available
            available_metrics = []
            for metric in ['revenue', 'operating_cash_flow', 'free_cash_flow']:
                if metric in financial_data.columns:
                    available_metrics.append(metric)
            
            if not available_metrics:
                st.error("No forecasting metrics available in the financial data.")
            else:
                cols = st.columns(3)
                
                with cols[0]:
                    selected_metric = st.selectbox("Select Metric to Forecast", available_metrics)
                
                with cols[1]:
                    forecast_years = st.number_input("Forecast Years", min_value=1, max_value=10, value=5, step=1)
                
                with cols[2]:
                    forecast_model = st.selectbox("Forecasting Model", ["Prophet", "XGBoost"])
                
                # Run forecasting
                if st.button("Generate Forecast"):
                    with st.spinner(f"Forecasting {selected_metric} for {forecast_years} years..."):
                        forecast, forecaster = forecast_financial_metrics(
                            financial_data, selected_metric, periods=forecast_years, freq='Y'
                        )
                        
                        if forecast is not None:
                            st.session_state.forecast_data = forecast
                            st.success(f"Successfully generated {selected_metric} forecast for {forecast_years} years.")
            
            # Display forecast if available
            if st.session_state.forecast_data is not None:
                st.subheader("Forecast Results")
                
                # Extract forecasts and split into historical and future periods
                forecast = st.session_state.forecast_data
                historical = forecast[forecast['is_history']].copy() if 'is_history' in forecast.columns else pd.DataFrame()
                future = forecast[~forecast['is_history']].copy() if 'is_history' in forecast.columns else forecast.copy()
                
                # Convert datetime to year for clearer display
                if not historical.empty:
                    historical['year'] = historical['ds'].dt.year
                
                future['year'] = future['ds'].dt.year
                
                # Display forecast data
                st.dataframe(future[['year', 'yhat', 'yhat_lower', 'yhat_upper']])
                
                # Plot the forecast
                st.subheader("Forecast Visualization")
                
                # Prepare data for plotting
                if not historical.empty:
                    plot_data = pd.concat([
                        historical[['ds', 'y']].rename(columns={'y': 'value'}).assign(type='Historical'),
                        future[['ds', 'yhat']].rename(columns={'yhat': 'value'}).assign(type='Forecast')
                    ])
                else:
                    plot_data = future[['ds', 'yhat']].rename(columns={'yhat': 'value'}).assign(type='Forecast')
                
                # Create plot
                fig = px.line(plot_data, x='ds', y='value', color='type',
                            title=f"{selected_metric.title()} Forecast",
                            labels={'ds': 'Date', 'value': f'{selected_metric.title()} (millions)'},
                            line_shape='linear')
                
                # Add confidence intervals
                fig.add_trace(go.Scatter(
                    x=future['ds'].tolist() + future['ds'].tolist()[::-1],
                    y=future['yhat_upper'].tolist() + future['yhat_lower'].tolist()[::-1],
                    fill='toself',
                    fillcolor='rgba(0,100,255,0.2)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo='skip',
                    showlegend=False,
                    name='Confidence Interval'
                ))
                
                fig.update_layout(hovermode="x unified")
                st.plotly_chart(fig, use_container_width=True)
                
                # Show scenarios
                if 'scenario_bull' in future.columns and 'scenario_bear' in future.columns:
                    st.subheader("Forecast Scenarios")
                    
                    # Create scenario plot
                    fig = go.Figure()
                    
                    # Add historical data if available
                    if not historical.empty:
                        fig.add_trace(go.Scatter(
                            x=historical['ds'], y=historical['y'],
                            mode='lines+markers',
                            name='Historical',
                            line=dict(color='black')
                        ))
                    
                    # Add forecasts
                    fig.add_trace(go.Scatter(
                        x=future['ds'], y=future['yhat'],
                        mode='lines',
                        name='Base Scenario',
                        line=dict(color='blue')
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=future['ds'], y=future['scenario_bull'],
                        mode='lines',
                        name='Bull Scenario',
                        line=dict(color='green', dash='dash')
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=future['ds'], y=future['scenario_bear'],
                        mode='lines',
                        name='Bear Scenario',
                        line=dict(color='red', dash='dash')
                    ))
                    
                    fig.update_layout(
                        title=f"{selected_metric.title()} Forecast Scenarios",
                        xaxis_title="Date",
                        yaxis_title=f"{selected_metric.title()} (millions)",
                        hovermode="x unified"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Display scenario growth rates
                    st.subheader("Scenario Growth Rates")
                    
                    # Calculate CAGR for each scenario
                    if not historical.empty:
                        last_historical = historical['y'].iloc[-1]
                        years = (future['ds'].iloc[-1] - historical['ds'].iloc[-1]).days / 365.25
                        
                        base_cagr = ((future['yhat'].iloc[-1] / last_historical) ** (1/years) - 1) * 100
                        bull_cagr = ((future['scenario_bull'].iloc[-1] / last_historical) ** (1/years) - 1) * 100
                        bear_cagr = ((future['scenario_bear'].iloc[-1] / last_historical) ** (1/years) - 1) * 100
                        
                        cols = st.columns(3)
                        cols[0].metric("Base Scenario CAGR", f"{base_cagr:.2f}%")
                        cols[1].metric("Bull Scenario CAGR", f"{bull_cagr:.2f}%")
                        cols[2].metric("Bear Scenario CAGR", f"{bear_cagr:.2f}%")
    
    # DCF Valuation page
    elif page == "DCF Valuation":
        st.header("Discounted Cash Flow Valuation")
        
        if (st.session_state.financial_data is None or 
            st.session_state.forecast_data is None or 
            'revenue' not in st.session_state.financial_data.columns):
            
            st.warning("Financial data and revenue forecast are required for DCF valuation. "
                    "Please complete the 'Financial Data' and 'Forecasting' sections first.")
        else:
            # DCF parameters
            st.subheader("DCF Model Parameters")
            
            cols = st.columns(3)
            with cols[0]:
                wacc = st.number_input("WACC (Discount Rate)", 
                                    min_value=0.01, max_value=0.30, value=0.08, step=0.005, format="%.3f")
            with cols[1]:
                terminal_growth = st.number_input("Terminal Growth Rate", 
                                               min_value=0.0, max_value=0.10, value=0.025, step=0.005, format="%.3f")
            with cols[2]:
                forecast_years = st.number_input("Forecast Period (Years)", 
                                              min_value=1, max_value=10, value=5, step=1)
            
            # Run DCF valuation
            if st.button("Calculate DCF Valuation"):
                with st.spinner("Calculating DCF valuation..."):
                    valuation, sensitivity, summary, dcf_model = calculate_dcf_valuation(
                        st.session_state.financial_data,
                        st.session_state.forecast_data,
                        st.session_state.company_info,
                        wacc=wacc,
                        terminal_growth=terminal_growth,
                        forecast_years=forecast_years
                    )
                    
                    if valuation is not None:
                        st.session_state.valuation_data = {
                            'valuation': valuation,
                            'sensitivity': sensitivity,
                            'summary': summary,
                            'dcf_model': dcf_model
                        }
                        st.success("DCF valuation completed successfully.")
            
            # Display valuation results if available
            if st.session_state.valuation_data is not None:
                valuation_data = st.session_state.valuation_data
                
                # Display valuation summary
                st.subheader("Valuation Results")
                
                # Format summary values
                summary = valuation_data['summary']
                currency = summary.get('currency', 'USD')
                
                # Create metrics for key values
                cols = st.columns(3)
                
                with cols[0]:
                    st.metric("Enterprise Value", 
                            f"{summary['enterprise_value']:,.2f}M {currency}" if 'enterprise_value' in summary else "N/A")
                
                with cols[1]:
                    st.metric("Share Price", 
                            f"{summary['share_price']:,.2f} {currency}" if 'share_price' in summary else "N/A")
                
                with cols[2]:
                    if 'current_price' in summary and summary['current_price'] is not None:
                        st.metric("Current Price", 
                                f"{summary['current_price']:,.2f} {currency}",
                                f"{summary['upside_potential']:+.2f}%" if 'upside_potential' in summary else "")
                    else:
                        st.metric("Current Price", "N/A")
                
                # More metrics
                cols = st.columns(3)
                
                with cols[0]:
                    st.metric("Terminal Value %", 
                            f"{summary['terminal_value_pct']:,.2f}%" if 'terminal_value_pct' in summary else "N/A")
                
                with cols[1]:
                    st.metric("WACC", f"{summary['wacc']*100:,.2f}%" if 'wacc' in summary else "N/A")
                
                with cols[2]:
                    st.metric("Terminal Growth", 
                            f"{summary['terminal_growth']*100:,.2f}%" if 'terminal_growth' in summary else "N/A")
                
                # Display cash flow projection
                st.subheader("Cash Flow Projection")
                
                # Get forecast data from DCF model
                dcf_model = valuation_data.get('dcf_model')
                if dcf_model and dcf_model.forecast_data is not None:
                    forecast = dcf_model.forecast_data
                    
                    # Display forecast table
                    st.dataframe(forecast[['revenue', 'revenue_growth', 'fcf_margin', 'fcf']])
                    
                    # Plot revenue and FCF
                    st.subheader("Revenue and FCF Projection")
                    
                    # Convert index to column for plotting
                    plot_data = forecast.reset_index().rename(columns={'index': 'year'})
                    
                    # Create a dual-axis plot
                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    
                    # Add revenue trace
                    fig.add_trace(
                        go.Bar(x=plot_data['year'], y=plot_data['revenue'], name="Revenue", opacity=0.7),
                        secondary_y=False,
                    )
                    
                    # Add FCF trace
                    fig.add_trace(
                        go.Scatter(x=plot_data['year'], y=plot_data['fcf'], name="Free Cash Flow", 
                                 mode="lines+markers", marker=dict(size=8)),
                        secondary_y=True,
                    )
                    
                    # Set titles
                    fig.update_layout(
                        title_text="Revenue and Free Cash Flow Projection",
                        hovermode="x unified"
                    )
                    
                    # Set y-axes titles
                    fig.update_yaxes(title_text="Revenue (millions)", secondary_y=False)
                    fig.update_yaxes(title_text="Free Cash Flow (millions)", secondary_y=True)
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                # Sensitivity analysis
                st.subheader("Sensitivity Analysis")
                sensitivity = valuation_data.get('sensitivity')
                
                if sensitivity is not None:
                    # Create heatmap
                    fig = px.imshow(sensitivity,
                                  labels=dict(x="Terminal Growth Rate", y="WACC", color="Share Price"),
                                  x=[f"{x*100:.1f}%" for x in sensitivity.columns],
                                  y=[f"{y*100:.1f}%" for y in sensitivity.index],
                                  color_continuous_scale="viridis")
                    
                    fig.update_layout(
                        title="Share Price Sensitivity to WACC and Terminal Growth",
                        xaxis_title="Terminal Growth Rate",
                        yaxis_title="WACC (Discount Rate)"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Add current price line if available
                    if 'current_price' in summary and summary['current_price'] is not None:
                        fair_price = summary['share_price']
                        current_price = summary['current_price']
                        
                        # Create a bar chart showing fair price vs current price
                        price_comparison = pd.DataFrame({
                            'Type': ['Fair Value', 'Current Price'],
                            'Price': [fair_price, current_price]
                        })
                        
                        fig = px.bar(price_comparison, x='Type', y='Price',
                                   color='Type', color_discrete_map={'Fair Value': 'green', 'Current Price': 'blue'},
                                   title=f"Fair Value vs Current Price ({currency})")
                        
                        # Add line for current price
                        fig.add_hline(y=current_price, line_dash="dash", line_color="black",
                                    annotation_text=f"Current: {current_price:.2f}", 
                                    annotation_position="bottom right")
                        
                        fig.update_layout(showlegend=False)
                        
                        st.plotly_chart(fig, use_container_width=True)
            
    # Summary Report page
    elif page == "Summary Report":
        st.header("Equity Valuation Summary Report")
        
        # Check if all required data is available
        if (st.session_state.company_info.get('name', '') == '' or
            st.session_state.financial_data is None or
            st.session_state.forecast_data is None or
            st.session_state.valuation_data is None):
            
            st.warning("Complete data is not available for summary report. "
                     "Please complete all previous sections first.")
            
            # Show checklist of completed sections
            st.subheader("Completion Status")
            st.markdown(f"- Company Information: {'✅' if st.session_state.company_info.get('name', '') != '' else '❌'}")
            st.markdown(f"- Financial Data: {'✅' if st.session_state.financial_data is not None else '❌'}")
            st.markdown(f"- Financial Forecast: {'✅' if st.session_state.forecast_data is not None else '❌'}")
            st.markdown(f"- DCF Valuation: {'✅' if st.session_state.valuation_data is not None else '❌'}")
            
        else:
            # Generate summary report
            company_info = st.session_state.company_info
            financial_data = st.session_state.financial_data
            forecast_data = st.session_state.forecast_data
            valuation_data = st.session_state.valuation_data
            summary = valuation_data.get('summary', {})
            currency = summary.get('currency', 'USD')
            
            # Company overview
            st.subheader(f"{company_info['name']} ({company_info['ticker']}) - Valuation Summary")
            
            # Key metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Fair Value", f"{summary.get('share_price', 0):,.2f} {currency}")
            with col2:
                st.metric("Current Price", f"{company_info.get('current_price', 0):,.2f} {currency}")
            with col3:
                upside = summary.get('upside_potential', 0)
                st.metric("Upside Potential", f"{upside:+,.2f}%", 
                        f"{'Undervalued' if upside > 0 else 'Overvalued'}")
            
            # Financial summary
            st.subheader("Financial Summary")
            
            # Extract yearly financial data
            if 'year' not in financial_data.columns and 'date' in financial_data.columns:
                financial_data['year'] = pd.DatetimeIndex(financial_data['date']).year
            
            yearly_data = financial_data.copy()
            if 'year' in yearly_data.columns:
                yearly_data = yearly_data.groupby('year').last().reset_index()
            
            # Get last year's data
            last_year_data = yearly_data.iloc[-1] if not yearly_data.empty else None
            
            if last_year_data is not None:
                cols = st.columns(3)
                
                with cols[0]:
                    if 'revenue' in last_year_data:
                        st.metric("Revenue", f"{last_year_data['revenue']:,.2f}M {currency}")
                
                with cols[1]:
                    if 'free_cash_flow' in last_year_data:
                        st.metric("Free Cash Flow", f"{last_year_data['free_cash_flow']:,.2f}M {currency}")
                
                with cols[2]:
                    if 'fcf_margin' in last_year_data:
                        st.metric("FCF Margin", f"{last_year_data['fcf_margin']*100:,.2f}%")
            
            # Forecast summary
            st.subheader("Growth Forecast Summary")
            
            # Get DCF forecast
            dcf_model = valuation_data.get('dcf_model')
            if dcf_model and dcf_model.forecast_data is not None:
                dcf_forecast = dcf_model.forecast_data
                
                # Calculate growth metrics
                forecast_years = dcf_forecast.index[-1] - dcf_forecast.index[0]
                start_revenue = dcf_forecast['revenue'].iloc[0]
                end_revenue = dcf_forecast['revenue'].iloc[-1]
                
                revenue_cagr = (end_revenue / start_revenue) ** (1 / forecast_years) - 1
                
                # Display metrics
                cols = st.columns(3)
                
                with cols[0]:
                    st.metric("Revenue CAGR", f"{revenue_cagr*100:,.2f}%")
                
                with cols[1]:
                    st.metric("Terminal Growth", f"{summary.get('terminal_growth', 0)*100:,.2f}%")
                
                with cols[2]:
                    st.metric("Terminal Value %", f"{summary.get('terminal_value_pct', 0):,.2f}%",
                            f"{'High dependency' if summary.get('terminal_value_pct', 0) > 70 else 'Balanced'}")
            
            # Valuation analysis
            st.subheader("Valuation Analysis")
            
            # Create a horizontal bar chart with key valuation metrics
            valuation_metrics = {
                'Enterprise Value': summary.get('enterprise_value', 0),
                'Net Debt': summary.get('net_debt', 0),
                'Equity Value': summary.get('equity_value', 0)
            }
            
            metrics_df = pd.DataFrame({
                'Metric': list(valuation_metrics.keys()),
                'Value': list(valuation_metrics.values())
            })
            
            fig = px.bar(metrics_df, y='Metric', x='Value', orientation='h',
                       title=f"Valuation Breakdown (Million {currency})",
                       height=300)
            
            fig.update_layout(xaxis_title=f"Value (Million {currency})", yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
            
            # Investment thesis
            st.subheader("Investment Thesis")
            
            # Get sentiment from MD&A summary if available
            sentiment_text = ""
            sentiment_data = st.session_state.summary.get('sentiment', {}) if hasattr(st.session_state, 'summary') else {}
            
            if sentiment_data:
                sentiment = sentiment_data.get('sentiment', 'neutral')
                confidence = sentiment_data.get('confidence', 'neutral')
                
                sentiment_text = f"Management tone is {sentiment.lower()} with {confidence.lower()} confidence. "
            
            # Generate investment thesis based on valuation and sentiment
            if upside > 20:
                thesis = f"Strong Buy - {company_info['name']} appears significantly undervalued by {abs(upside):.1f}%. "
            elif upside > 10:
                thesis = f"Buy - {company_info['name']} appears moderately undervalued by {abs(upside):.1f}%. "
            elif upside > -10:
                thesis = f"Hold - {company_info['name']} appears fairly valued (within ±10% of fair value). "
            elif upside > -20:
                thesis = f"Sell - {company_info['name']} appears moderately overvalued by {abs(upside):.1f}%. "
            else:
                thesis = f"Strong Sell - {company_info['name']} appears significantly overvalued by {abs(upside):.1f}%. "
            
            thesis += sentiment_text
            
            # Add growth commentary
            if revenue_cagr > 0.15:
                thesis += f"The company shows strong projected growth with a {revenue_cagr*100:.1f}% revenue CAGR. "
            elif revenue_cagr > 0.05:
                thesis += f"The company shows moderate projected growth with a {revenue_cagr*100:.1f}% revenue CAGR. "
            else:
                thesis += f"The company shows modest projected growth with a {revenue_cagr*100:.1f}% revenue CAGR. "
            
            # Add terminal value commentary
            if summary.get('terminal_value_pct', 0) > 75:
                thesis += f"Note that {summary.get('terminal_value_pct', 0):.1f}% of the valuation comes from terminal value, indicating high dependency on long-term growth assumptions."
            elif summary.get('terminal_value_pct', 0) > 60:
                thesis += f"The valuation is moderately dependent on terminal value ({summary.get('terminal_value_pct', 0):.1f}% of total value)."
            else:
                thesis += f"The valuation is well-balanced with terminal value contributing {summary.get('terminal_value_pct', 0):.1f}% of total value."
            
            st.write(thesis)
            
            # Key risks
            st.subheader("Key Risks and Considerations")
            
            risk_factors = []
            
            # Add risks based on valuation
            if summary.get('terminal_value_pct', 0) > 70:
                risk_factors.append("High terminal value dependency makes the valuation sensitive to long-term growth assumptions.")
            
            if revenue_cagr > 0.15:
                risk_factors.append("The model assumes high revenue growth that may be difficult to achieve.")
            
            if summary.get('wacc', 0) < 0.08:
                risk_factors.append("Low discount rate (WACC) may underestimate risk and overvalue the company.")
            
            # Add sentiment risks if available
            if 'negative_points' in sentiment_data:
                for point in sentiment_data['negative_points']:
                    risk_factors.append(point)
            
            # If no risks identified, add generic ones
            if not risk_factors:
                risk_factors = [
                    "Changes in competitive landscape may impact growth assumptions.",
                    "Macroeconomic factors could affect discount rates and growth projections.",
                    "Regulatory changes may impact the company's operations and profitability."
                ]
            
            for risk in risk_factors:
                st.markdown(f"- {risk}")
            
            # Export options
            st.subheader("Export Report")
            
            if st.button("Generate PDF Report"):
                st.info("PDF report feature will be implemented in a future update.")
            
            # Allow downloading the valuation model as Excel
            if dcf_model:
                with io.BytesIO() as buffer:
                    # Create Excel writer
                    writer = pd.ExcelWriter(buffer, engine='xlsxwriter')
                    
                    # Write company info
                    pd.DataFrame([company_info]).T.reset_index().rename(
                        columns={'index': 'Parameter', 0: 'Value'}).to_excel(writer, sheet_name='Company Info', index=False)
                    
                    # Write model parameters
                    model_params = {
                        'wacc': dcf_model.wacc,
                        'terminal_growth': dcf_model.terminal_growth,
                        'forecast_years': dcf_model.forecast_years,
                        'tax_rate': dcf_model.tax_rate
                    }
                    
                    pd.DataFrame([model_params]).T.reset_index().rename(
                        columns={'index': 'Parameter', 0: 'Value'}).to_excel(writer, sheet_name='Model Parameters', index=False)
                    
                    # Write forecast data
                    if dcf_model.forecast_data is not None:
                        dcf_model.forecast_data.to_excel(writer, sheet_name='Forecast')
                    
                    # Write valuation data
                    if dcf_model.valuation_data is not None:
                        dcf_model.valuation_data.to_excel(writer, sheet_name='Valuation')
                    
                    # Write summary
                    pd.DataFrame([summary]).T.reset_index().rename(
                        columns={'index': 'Metric', 0: 'Value'}).to_excel(writer, sheet_name='Summary', index=False)
                    
                    # Save Excel file
                    writer.save()
                    
                    # Offer download
                    st.download_button(
                        label="Download Valuation Model (Excel)",
                        data=buffer.getvalue(),
                        file_name=f"{company_info['ticker']}_DCF_Valuation.xlsx",
                        mime="application/vnd.ms-excel"
                    )

# Run the app
if __name__ == '__main__':
    # Fix for plotly_subplots import
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    
    main()