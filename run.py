#!/usr/bin/env python
"""
Run script for the AI-Powered Equity Valuation Dashboard.
"""

import os
import sys
import logging
import argparse
import subprocess

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def check_dependencies():
    """Check if required packages are installed."""
    try:
        import streamlit
        import pandas
        import numpy
        import plotly
        import yfinance
        import openai
        import fitz  # PyMuPDF
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.info("Please install the required packages using: pip install -r requirements.txt")
        return False
    
    return True

def run_streamlit(port=8501, browser=True, allow_models=True):
    """Run the Streamlit dashboard."""
    os.environ["STREAMLIT_SERVER_PORT"] = str(port)
    if not browser:
        os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"
    
    # Check if we need to allow downloading/upgrading Prophet and other models
    if allow_models:
        # Some models like Prophet might try to download components
        os.environ["CMDSTAN_VERIFY_PLATFORM_LIBS"] = "0"
    
    # Run Streamlit
    logger.info(f"Starting Streamlit server on port {port}...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard/app.py"])

def run_unit_tests():
    """Run unit tests."""
    logger.info("Running unit tests...")
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"])

def setup_project():
    """Ensure project structure exists."""
    # Create necessary directories if they don't exist
    for directory in ["data", "temp", "results"]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"Created directory: {directory}")

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="AI-Powered Equity Valuation Dashboard")
    parser.add_argument("--port", type=int, default=8501, help="Port to run Streamlit on")
    parser.add_argument("--no-browser", action="store_true", help="Don't open browser automatically")
    parser.add_argument("--test", action="store_true", help="Run unit tests")
    parser.add_argument("--setup", action="store_true", help="Setup project structure")
    
    args = parser.parse_args()
    
    if args.setup:
        setup_project()
    
    if args.test:
        run_unit_tests()
        return
    
    if not check_dependencies():
        return
    
    run_streamlit(port=args.port, browser=not args.no_browser)

if __name__ == "__main__":
    main()