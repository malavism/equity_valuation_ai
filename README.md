# AI-Powered Equity Valuation Dashboard

An end-to-end web application that leverages NLP and machine learning to extract insights from SEC filings and compute intrinsic values for publicly traded companies.

## 🎯 Features

- Extract and summarize Management Discussion & Analysis sections from 10-K/10-Q filings
- Forecast financial metrics using time-series ML models
- Run comprehensive DCF (Discounted Cash Flow) valuations
- Generate plain-language summaries using NLP
- Visualize valuation drivers and sensitivities

## 🏗️ Project Structure

```
equity_valuation_ai/
│
├── data/               # Raw 10-K filings, financial data
├── notebooks/          # Experimentation space
├── src/                # Core logic
│   ├── nlp_parser.py          ← Extracts MD&A section from 10-K
│   ├── summarizer.py          ← Summarizes MD&A using GPT
│   ├── preprocessor.py        ← Cleans and standardizes financial data
│   ├── forecaster.py          ← Forecasts revenue or FCF
│   ├── dcf_model.py           ← Calculates enterprise value & share price
│   ├── utils.py               ← Helper functions
│
├── dashboard/          # Streamlit-based frontend
├── tests/              # Unit and integration tests
├── .env                # Environment variables (API keys, etc.)
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

## 🧰 Tech Stack

- **Core**: Python 3.10+
- **NLP**: PyMuPDF, pdfminer.six, spaCy, OpenAI API
- **Forecasting**: Prophet, XGBoost
- **Financial Logic**: NumPy, pandas
- **Data Sources**: yfinance, Alpha Vantage API
- **Dashboard**: Streamlit, Plotly
- **Testing**: pytest

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- API keys for OpenAI and Alpha Vantage
- Git

### Installation

1. Clone the repository
   ```bash
   git clone https://github.com/yourusername/equity_valuation_ai.git
   cd equity_valuation_ai
   ```

2. Create and activate a virtual environment
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

4. Set up environment variables
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

5. Run the application
   ```bash
   streamlit run dashboard/app.py
   ```

## 📈 Usage

1. Upload a 10-K or 10-Q filing (PDF format)
2. The application will extract relevant sections and financial data
3. View the AI-generated summary of the Management Discussion & Analysis
4. Examine forecasted financial metrics
5. Review the DCF valuation and sensitivity analysis
6. Export a detailed report

## 🧪 Testing

Run tests with:
```bash
pytest
```

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgements

- OpenAI for GPT models
- Prophet by Facebook Research
- Yahoo Finance API