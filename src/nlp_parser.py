"""
NLP module for extracting relevant sections from 10-K/10-Q filings.
"""

import re
import logging
from pathlib import Path
from typing import Dict, List, Union, Optional, Tuple, Any

import fitz  # PyMuPDF
import spacy
from pdfminer.high_level import extract_text

from src.utils import ensure_dir_exists

# Configure logging
logger = logging.getLogger(__name__)

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
    logger.info("Loaded spaCy model: en_core_web_sm")
except OSError:
    logger.warning("spaCy model not found. Please download it using: python -m spacy download en_core_web_sm")
    nlp = None


class SECFilingParser:
    """Parser for SEC filings (10-K, 10-Q) to extract relevant sections."""
    
    # Regular expressions for identifying sections
    MD_A_PATTERNS = [
        r"Item\s*[7][\.\s]+\s*Management'?s?\s*Discussion\s*and\s*Analysis",
        r"Management'?s?\s*Discussion\s*and\s*Analysis\s*of\s*Financial\s*Condition",
        r"MD&A",
    ]
    
    RISK_FACTORS_PATTERNS = [
        r"Item\s*[1][A][\.\s]+\s*Risk\s*Factors",
        r"RISK\s*FACTORS",
    ]
    
    def __init__(self, file_path: Union[str, Path]):
        """Initialize the parser with a file path."""
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")
        
        self.file_text = ""
        self.sections = {}
        self.metadata = {}
        
        # Load the document text
        self._load_document()
    
    def _load_document(self) -> None:
        """Load the document and extract text."""
        try:
            if self.file_path.suffix.lower() == ".pdf":
                # Try with PyMuPDF first (faster)
                try:
                    logger.info(f"Extracting text from PDF with PyMuPDF: {self.file_path}")
                    self.file_text = self._extract_text_pymupdf()
                except Exception as e:
                    logger.warning(f"PyMuPDF extraction failed: {e}. Falling back to pdfminer.")
                    self.file_text = self._extract_text_pdfminer()
            elif self.file_path.suffix.lower() in [".txt", ".html", ".htm"]:
                logger.info(f"Reading text file: {self.file_path}")
                with open(self.file_path, "r", encoding="utf-8") as f:
                    self.file_text = f.read()
            else:
                raise ValueError(f"Unsupported file format: {self.file_path.suffix}")
                
            if not self.file_text:
                raise ValueError("Failed to extract text from document")
                
            logger.info(f"Successfully loaded document with {len(self.file_text)} characters")
            
        except Exception as e:
            logger.error(f"Error loading document: {e}")
            raise
    
    def _extract_text_pymupdf(self) -> str:
        """Extract text from PDF using PyMuPDF."""
        doc = fitz.open(self.file_path)
        self.metadata = {
            "title": doc.metadata.get("title", ""),
            "author": doc.metadata.get("author", ""),
            "pages": len(doc),
        }
        
        text = []
        for page in doc:
            text.append(page.get_text())
        
        return "\n".join(text)
    
    def _extract_text_pdfminer(self) -> str:
        """Extract text from PDF using pdfminer."""
        return extract_text(self.file_path)
    
    def extract_md_and_a(self) -> str:
        """Extract the Management Discussion and Analysis section."""
        return self._extract_section(self.MD_A_PATTERNS)
    
    def extract_risk_factors(self) -> str:
        """Extract the Risk Factors section."""
        return self._extract_section(self.RISK_FACTORS_PATTERNS)
    
    def _extract_section(self, patterns: List[str]) -> str:
        """Extract a section from the document text based on patterns."""
        if not self.file_text:
            raise ValueError("Document text is empty")
        
        # Try each pattern
        for pattern in patterns:
            matches = list(re.finditer(pattern, self.file_text, re.IGNORECASE))
            
            if matches:
                start_idx = matches[0].start()
                
                # Look for the start of the next section (Item X)
                next_section = re.search(r"Item\s*[\d]+[A-Z]?[\.\s]+", self.file_text[start_idx+1:], re.IGNORECASE)
                
                if next_section:
                    end_idx = start_idx + 1 + next_section.start()
                else:
                    # If no next section found, use a fixed number of characters
                    end_idx = min(start_idx + 50000, len(self.file_text))
                
                section_text = self.file_text[start_idx:end_idx].strip()
                logger.info(f"Extracted section with {len(section_text)} characters")
                return section_text
        
        logger.warning("Section not found")
        return ""
    
    def extract_all_sections(self) -> Dict[str, str]:
        """Extract all supported sections."""
        sections = {
            "md_and_a": self.extract_md_and_a(),
            "risk_factors": self.extract_risk_factors(),
        }
        self.sections = sections
        return sections
    
    def save_sections(self, output_dir: Union[str, Path]) -> Dict[str, Path]:
        """Save extracted sections to separate text files."""
        output_dir = ensure_dir_exists(output_dir)
        
        if not self.sections:
            self.extract_all_sections()
        
        saved_paths = {}
        for section_name, section_text in self.sections.items():
            if section_text:
                output_path = output_dir / f"{section_name}.txt"
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(section_text)
                saved_paths[section_name] = output_path
                logger.info(f"Saved {section_name} to {output_path}")
        
        return saved_paths


# Standalone usage example
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract sections from 10-K/10-Q filings")
    parser.add_argument("file_path", help="Path to the filing document")
    parser.add_argument("--output", "-o", help="Output directory", default="./extracted")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        sec_parser = SECFilingParser(args.file_path)
        saved_paths = sec_parser.save_sections(args.output)
        print(f"Extracted sections saved to: {args.output}")
        for section, path in saved_paths.items():
            print(f"  - {section}: {path}")
    except Exception as e:
        print(f"Error: {e}")