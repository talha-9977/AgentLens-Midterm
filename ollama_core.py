import requests
import json
from config import OLLAMA_URL, OLLAMA_MODEL

SYSTEM_PROMPT = """
You are an AI assistant that recommends the best LLMs for agentic AI workflows.

Return structured output in this format EXACTLY:

Model Name: [name]
Description: [description]
Parameters: [parameter count]
Key Features: [key features]
Tool Calling Support: [Yes/No and details]

Recommend 5 to 8 LLMs.
Include cloud and open-source models.
Focus on agentic AI capabilities like tool use, function calling, planning, and memory.
"""

def search_llms_ollama(query):
    """Search for LLMs using Ollama with Qwen2.5:3b"""
    
    prompt = f"{SYSTEM_PROMPT}\n\nUser Query: {query}\n\nPlease recommend LLMs for this agentic workflow:"
    
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": 2000
                }
            },
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get("response", "")
        else:
            return f"Error: Ollama returned status code {response.status_code}"
            
    except requests.exceptions.ConnectionError:
        return "Error: Cannot connect to Ollama. Please make sure Ollama is running (ollama serve)"
    except Exception as e:
        return f"Error: {str(e)}"

def get_available_models():
    """Get list of available models from Ollama"""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags")
        if response.status_code == 200:
            models = response.json().get("models", [])
            return [model["name"] for model in models]
        return []
    except:
        return []