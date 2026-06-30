import os
import json
import logging
from typing import List, Dict, Any, Optional
import jsonlines
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

def setup_logger(name: str = "vedaz", log_file: Optional[str] = None) -> logging.Logger:
    """Setup and return a logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            fh = logging.FileHandler(log_file)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
            
    return logger

def load_jsonl(filepath: str) -> List[Dict[str, Any]]:
    """Load a JSONL file."""
    data = []
    try:
        with jsonlines.open(filepath) as reader:
            for obj in reader:
                data.append(obj)
    except Exception as e:
        logger = setup_logger()
        logger.error(f"Failed to load JSONL from {filepath}: {e}")
    return data

def save_jsonl(data: List[Dict[str, Any]], filepath: str) -> None:
    """Save data to a JSONL file."""
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with jsonlines.open(filepath, mode='w') as writer:
            writer.write_all(data)
    except Exception as e:
        logger = setup_logger()
        logger.error(f"Failed to save JSONL to {filepath}: {e}")

def get_openai_client() -> OpenAI:
    """Return a configured OpenAI client."""
    # We use the OpenAI SDK with Groq's base URL for compatibility
    return OpenAI(
        base_url="https://api.groq.com/openai/v1"
    )

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def retry_api(func, *args, **kwargs):
    """Wrapper to retry API calls using tenacity."""
    return func(*args, **kwargs)

def call_llm(messages: List[Dict[str, Any]], model: str = "llama-3.1-8b-instant", temperature: float = 0.7, response_format: Optional[Dict] = None) -> str:
    """Call the LLM API and return the response text."""
    client = get_openai_client()
    
    def _make_call():
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format:
            kwargs["response_format"] = response_format
            
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content
        
    return retry_api(_make_call)

def token_counter(text: str, model: str = "cl100k_base") -> int:
    """Count estimated tokens for a string."""
    try:
        encoding = tiktoken.get_encoding(model)
        return len(encoding.encode(text))
    except Exception:
        # Fallback if tiktoken fails
        return len(text.split())
