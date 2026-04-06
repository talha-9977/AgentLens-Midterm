import os
from dotenv import load_dotenv

load_dotenv()

# Ollama configuration
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:3b"  # Your chosen model

# OpenAI is no longer needed, but keep if you want fallback
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
USE_OPENAI_FALLBACK = False  # Set to True if you want OpenAI as backup