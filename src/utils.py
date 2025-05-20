"""
Utility functions for the equity valuation AI project.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Union, Any, Optional
import json
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Constants
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
DEFAULT_WACC = float(os.getenv("DEFAULT_WACC", 0.08))
DEFAULT_TERMINAL_GROWTH = float(os.getenv("DEFAULT_TERMINAL_GROWTH", 0.025))
DEFAULT_FORECAST_YEARS = int(os.getenv("DEFAULT_FORECAST_YEARS", 5))


def ensure_dir_exists(directory: Union[str, Path]) -> Path:
    """Ensure a directory exists, create it if it doesn't."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(data: Dict[str, Any], file_path: Union[str, Path]) -> None:
    """Save data as a JSON file."""
    file_path = Path(file_path)
    ensure_dir_exists(file_path.parent)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    logger.info(f"Saved JSON to {file_path}")


def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load data from a JSON file."""
    file_path = Path(file_path)
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"Loaded JSON from {file_path}")
    return data


def save_dataframe(df: pd.DataFrame, file_path: Union[str, Path], file_format: str = "csv") -> None:
    """Save a pandas DataFrame to a file."""
    file_path = Path(file_path)
    ensure_dir_exists(file_path.parent)
    
    if file_format.lower() == "csv":
        df.to_csv(file_path, index=True)
    elif file_format.lower() == "excel" or file_format.lower() == "xlsx":
        df.to_excel(file_path, index=True)
    elif file_format.lower() == "parquet":
        df.to_parquet(file_path, index=True)
    else:
        raise ValueError(f"Unsupported file format: {file_format}")
    
    logger.info(f"Saved DataFrame to {file_path}")


def load_dataframe(file_path: Union[str, Path], file_format: Optional[str] = None) -> pd.DataFrame:
    """Load a pandas DataFrame from a file."""
    file_path = Path(file_path)
    
    if file_format is None:
        file_format = file_path.suffix.lstrip(".")
    
    if file_format.lower() in ["csv", ".csv"]:
        df = pd.read_csv(file_path, index_col=0)
    elif file_format.lower() in ["excel", "xlsx", ".xlsx", ".xls"]:
        df = pd.read_excel(file_path, index_col=0)
    elif file_format.lower() in ["parquet", ".parquet"]:
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_format}")
    
    logger.info(f"Loaded DataFrame from {file_path}")
    return df


def get_api_key(service_name: str) -> str:
    """Get API key for a specified service from environment variables."""
    key_name = f"{service_name.upper()}_API_KEY"
    api_key = os.getenv(key_name)
    
    if not api_key:
        raise ValueError(f"Missing API key for {service_name}. Set the {key_name} environment variable.")
    
    return api_key