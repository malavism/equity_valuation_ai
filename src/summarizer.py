"""
Summarizer module for generating plain-language summaries of financial documents.
Uses the OpenAI API to create concise summaries of Management Discussion & Analysis.
"""

import os
import logging
from typing import Dict, List, Union, Optional, Any
from pathlib import Path
import json
import openai
from dotenv import load_dotenv

from src.utils import ensure_dir_exists, get_api_key, save_json

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

# Set up OpenAI API key
try:
    openai.api_key = get_api_key("openai")
except ValueError as e:
    logger.warning(f"OpenAI API key not found: {e}")


class DocumentSummarizer:
    """
    Summarizes financial documents using the OpenAI API.
    """
    
    # Default prompts for different summarization types
    DEFAULT_PROMPTS = {
        "md_and_a": """
        You are a financial analyst with expertise in interpreting corporate filings.
        The following text is the Management's Discussion and Analysis section from a 10-K or 10-Q filing.
        
        Please provide a concise summary (max 500 words) that includes:
        1. Key financial results and trends
        2. Major operational developments
        3. Management's forward-looking statements
        4. Any significant risks or challenges mentioned
        
        Focus on extracting quantitative information and important qualitative insights.
        Use bullet points where appropriate for clarity.
        
        Text to summarize:
        {text}
        """,
        
        "risk_factors": """
        You are a risk assessment expert analyzing a company's SEC filing.
        The following text is from the Risk Factors section of a 10-K or 10-Q filing.
        
        Please provide a concise summary (max 400 words) that:
        1. Identifies the top 5-7 most significant risks facing the company
        2. Categorizes risks (operational, financial, regulatory, competitive, etc.)
        3. Highlights any new or escalated risks compared to typical industry risks
        4. Evaluates which risks appear most likely to materialize
        
        Organize the output in a clear, structured format with headings.
        
        Text to summarize:
        {text}
        """,
        
        "financial_statement": """
        You are a financial data analyst with expertise in corporate financial statements.
        The following text contains financial statement data from a company's report.
        
        Please provide a concise analysis (max 300 words) that includes:
        1. Key metrics and their year-over-year or quarter-over-quarter changes
        2. Significant trends in revenue, profits, and cash flow
        3. Notable items or anomalies in the financial data
        4. The overall financial health indicated by these statements
        
        Include specific numbers and percentages in your analysis.
        
        Text to analyze:
        {text}
        """
    }
    
    def __init__(self, model: str = "gpt-3.5-turbo"):
        """
        Initialize the summarizer with the specified OpenAI model.
        
        Args:
            model: OpenAI model to use for summarization
        """
        if not openai.api_key:
            raise ValueError("OpenAI API key is not set. Please set the OPENAI_API_KEY environment variable.")
        
        self.model = model
        logger.info(f"Initialized DocumentSummarizer with model: {model}")
    
    def summarize_text(self, text: str, prompt_template: Optional[str] = None, 
                      document_type: str = "md_and_a", max_tokens: int = 1000, 
                      temperature: float = 0.5) -> str:
        """
        Generate a summary of the provided text.
        
        Args:
            text: Text to summarize
            prompt_template: Custom prompt template (if None, uses default based on document_type)
            document_type: Type of document ('md_and_a', 'risk_factors', 'financial_statement')
            max_tokens: Maximum number of tokens in the response
            temperature: Controls randomness (0-1, lower is more deterministic)
            
        Returns:
            Summarized text
        """
        if not text:
            raise ValueError("No text provided for summarization")
        
        # Select prompt template
        if prompt_template is None:
            if document_type in self.DEFAULT_PROMPTS:
                prompt_template = self.DEFAULT_PROMPTS[document_type]
            else:
                raise ValueError(f"Unknown document type: {document_type}")
        
        # Format the prompt with the text to summarize
        prompt = prompt_template.format(text=text)
        
        try:
            # Limit the text length to avoid token limits
            if len(text) > 25000:
                logger.warning(f"Text exceeds 25000 characters, truncating to first 25000 characters")
                text = text[:25000]
            
            # Make API call
            logger.info(f"Calling OpenAI API with model {self.model}")
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a financial expert who creates concise, informative summaries."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            summary = response.choices[0].message.content.strip()
            logger.info(f"Successfully generated summary of {len(summary)} characters")
            return summary
            
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            raise
    
    def summarize_file(self, file_path: Union[str, Path], document_type: str = "md_and_a",
                      output_file: Optional[Union[str, Path]] = None) -> str:
        """
        Summarize text from a file.
        
        Args:
            file_path: Path to the file containing text to summarize
            document_type: Type of document ('md_and_a', 'risk_factors', 'financial_statement')
            output_file: Path to save the summary (if None, doesn't save)
            
        Returns:
            Summarized text
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Read the file
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        
        # Generate summary
        summary = self.summarize_text(text, document_type=document_type)
        
        # Save the summary if output_file is specified
        if output_file:
            output_file = Path(output_file)
            ensure_dir_exists(output_file.parent)
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(summary)
            logger.info(f"Saved summary to {output_file}")
        
        return summary
    
    def summarize_sentiment(self, text: str, max_tokens: int = 500) -> Dict[str, Any]:
        """
        Analyze sentiment and tone of financial text.
        
        Args:
            text: Text to analyze
            max_tokens: Maximum number of tokens in the response
            
        Returns:
            Dictionary with sentiment analysis
        """
        prompt = """
        You are a financial sentiment analysis expert.
        Analyze the sentiment, tone, and confidence level in the following text from a financial document.
        
        Please provide:
        1. Overall sentiment (very negative, negative, neutral, positive, very positive)
        2. Confidence level expressed by management (uncertain, cautious, neutral, confident, very confident)
        3. Key positive points (max 3)
        4. Key negative points or risks (max 3)
        5. Notable hedging language or disclaimers
        
        Format the response as valid JSON with the following structure:
        {
          "sentiment": "string",
          "confidence": "string",
          "positive_points": ["string", "string", "string"],
          "negative_points": ["string", "string", "string"],
          "hedging_language": "string"
        }
        
        Text to analyze:
        {text}
        """
        
        formatted_prompt = prompt.format(text=text[:15000])  # Limit text length
        
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a financial sentiment analysis expert who returns JSON."},
                    {"role": "user", "content": formatted_prompt}
                ],
                max_tokens=max_tokens,
                temperature=0.3
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # Extract JSON object from the response
            try:
                # Find the JSON object in the response
                if "```json" in result_text:
                    json_str = result_text.split("```json")[1].split("```")[0].strip()
                elif "```" in result_text:
                    json_str = result_text.split("```")[1].strip()
                else:
                    json_str = result_text
                
                result = json.loads(json_str)
                logger.info("Successfully parsed sentiment analysis result")
                return result
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON from API response: {e}")
                logger.debug(f"Raw response: {result_text}")
                
                # Fallback response with error info
                return {
                    "sentiment": "unknown",
                    "confidence": "unknown",
                    "positive_points": [],
                    "negative_points": [],
                    "hedging_language": "Error parsing sentiment result",
                    "error": str(e),
                    "raw_response": result_text
                }
                
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {e}")
            raise
    
    def extract_key_metrics(self, text: str, max_tokens: int = 500) -> Dict[str, Any]:
        """
        Extract key financial metrics from text.
        
        Args:
            text: Text to analyze
            max_tokens: Maximum number of tokens in the response
            
        Returns:
            Dictionary with extracted metrics
        """
        prompt = """
        You are a financial data extraction expert.
        Extract key financial metrics and figures from the following text from a financial document.
        
        Focus on extracting:
        1. Revenue figures (total, segments, growth rates)
        2. Profit metrics (gross margin, operating margin, net income)
        3. Cash flow information
        4. Key operational KPIs mentioned
        5. Any guidance or future projections
        
        Format the response as valid JSON where keys are metric names and values are the extracted figures.
        Include the unit (%, $M, etc.) and time period (Q1, FY22, etc.) in the value when available.
        
        Text to analyze:
        {text}
        """
        
        formatted_prompt = prompt.format(text=text[:15000])  # Limit text length
        
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a financial metrics extraction expert who returns JSON."},
                    {"role": "user", "content": formatted_prompt}
                ],
                max_tokens=max_tokens,
                temperature=0.3
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # Extract JSON object from the response
            try:
                # Find the JSON object in the response
                if "```json" in result_text:
                    json_str = result_text.split("```json")[1].split("```")[0].strip()
                elif "```" in result_text:
                    json_str = result_text.split("```")[1].strip()
                else:
                    json_str = result_text
                
                result = json.loads(json_str)
                logger.info("Successfully extracted key metrics")
                return result
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON from API response: {e}")
                logger.debug(f"Raw response: {result_text}")
                
                return {
                    "error": str(e),
                    "raw_response": result_text
                }
                
        except Exception as e:
            logger.error(f"Error extracting metrics: {e}")
            raise
    
    def get_comprehensive_analysis(self, text: str, company_name: str = "",
                                  output_file: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """
        Generate a comprehensive analysis of a financial document.
        
        Args:
            text: Text to analyze
            company_name: Name of the company (optional)
            output_file: Path to save the analysis (if None, doesn't save)
            
        Returns:
            Dictionary with comprehensive analysis
        """
        try:
            # Generate all three types of analyses
            logger.info("Generating comprehensive analysis...")
            
            summary = self.summarize_text(text, document_type="md_and_a")
            sentiment = self.summarize_sentiment(text)
            metrics = self.extract_key_metrics(text)
            
            # Combine results
            analysis = {
                "company_name": company_name,
                "summary": summary,
                "sentiment_analysis": sentiment,
                "key_metrics": metrics,
                "document_length": len(text)
            }
            
            # Save if output_file is specified
            if output_file:
                save_json(analysis, output_file)
                logger.info(f"Saved comprehensive analysis to {output_file}")
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error generating comprehensive analysis: {e}")
            raise


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Summarize financial documents")
    parser.add_argument("file_path", help="Path to the document file")
    parser.add_argument("--type", "-t", help="Document type", choices=["md_and_a", "risk_factors", "financial_statement"], default="md_and_a")
    parser.add_argument("--output", "-o", help="Output file path")
    parser.add_argument("--model", "-m", help="OpenAI model to use", default="gpt-3.5-turbo")
    parser.add_argument("--company", "-c", help="Company name (for comprehensive analysis)")
    parser.add_argument("--comprehensive", help="Generate comprehensive analysis", action="store_true")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        summarizer = DocumentSummarizer(model=args.model)
        
        if args.comprehensive:
            # Read the file
            with open(args.file_path, "r", encoding="utf-8") as f:
                text = f.read()
            
            # Generate comprehensive analysis
            output_file = args.output if args.output else "comprehensive_analysis.json"
            analysis = summarizer.get_comprehensive_analysis(text, args.company, output_file)
            
            print(f"Comprehensive analysis saved to {output_file}")
            print(f"\nSummary Preview:")
            print(f"---------------")
            print(analysis["summary"][:300] + "..." if len(analysis["summary"]) > 300 else analysis["summary"])
            print(f"\nSentiment: {analysis['sentiment_analysis'].get('sentiment', 'unknown')}")
            print(f"Confidence: {analysis['sentiment_analysis'].get('confidence', 'unknown')}")
        else:
            # Simple summarization
            output_file = args.output
            summary = summarizer.summarize_file(args.file_path, args.type, output_file)
            
            if output_file:
                print(f"Summary saved to {output_file}")
            else:
                print("\nSummary:")
                print("--------")
                print(summary)
    except Exception as e:
        print(f"Error: {e}")