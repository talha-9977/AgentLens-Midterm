
import requests
from config import OLLAMA_URL

def get_ollama_models():
    """Get detailed information about Ollama models"""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            
            data = []
            for model in models:
                data.append({
                    "Name": model.get("name", "Unknown"),
                    "Size": format_size(model.get("size", 0)),
                    "Family": model.get("details", {}).get("family", "Unknown"),
                    "Parameter Size": model.get("details", {}).get("parameter_size", "Unknown"),
                    "Quantization": model.get("details", {}).get("quantization_level", "Unknown")
                })
            return data
        return []
    except requests.exceptions.ConnectionError:
        return []
    except Exception as e:
        print(f"Error fetching Ollama models: {e}")
        return []

def format_size(size_bytes):
    """Format bytes to human readable size"""
    if size_bytes == 0 or size_bytes == "Unknown":
        return "Unknown"
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"

def check_qwen_installed():
    """Check if Qwen2.5:3b is installed"""
    models = get_ollama_models()
    return any(model["Name"] == "qwen2.5:3b" for model in models)

def pull_qwen_model():
    """Pull Qwen2.5:3b model if not installed"""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/pull",
            json={"name": "qwen2.5:3b"},
            stream=True,
            timeout=300
        )
        return response.status_code == 200
    except:
        return False