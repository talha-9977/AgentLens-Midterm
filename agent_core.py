import pandas as pd
import re

def parse_response(text):
    """Parse the LLM response into structured data"""
    
    # If there's an error message, return empty DataFrame
    if text.startswith("Error:"):
        return pd.DataFrame()
    
    # Split by "Model Name:" pattern
    models = re.split(r'Model Name:\s*', text)
    
    data = []
    
    for model_block in models[1:]:  # Skip the first empty part
        lines = model_block.strip().split('\n')
        
        name = lines[0].strip() if lines else "Unknown"
        
        description = ""
        parameters = ""
        features = ""
        tool_support = ""
        
        for line in lines[1:]:  # Skip the name line
            line_lower = line.lower()
            if 'description:' in line_lower:
                description = line.split(':', 1)[1].strip()
            elif 'parameters:' in line_lower:
                parameters = line.split(':', 1)[1].strip()
            elif 'key features:' in line_lower:
                features = line.split(':', 1)[1].strip()
            elif 'tool calling support:' in line_lower or 'tool support:' in line_lower:
                tool_support = line.split(':', 1)[1].strip()
        
        # Only add if we have at least a name
        if name and name != "Unknown":
            data.append({
                "Name": name,
                "Description": description,
                "Parameters": parameters,
                "Features": features,
                "Tool Support": tool_support
            })
    
    df = pd.DataFrame(data)
    return df

# Fallback data in case Ollama fails
def get_fallback_data():
    """Return fallback LLM recommendations"""
    return pd.DataFrame([
        {
            "Name": "Qwen2.5-3B",
            "Description": "Lightweight open-source model excellent for agentic workflows",
            "Parameters": "3 billion",
            "Features": "Tool use, function calling, JSON mode, multilingual",
            "Tool Support": "Yes, excellent tool calling support"
        },
        {
            "Name": "Llama 3 8B",
            "Description": "Meta's powerful open-source model for agent tasks",
            "Parameters": "8 billion",
            "Features": "Strong reasoning, tool use, long context",
            "Tool Support": "Yes"
        },
        {
            "Name": "Mistral 7B",
            "Description": "Efficient open-source model with strong agent capabilities",
            "Parameters": "7 billion",
            "Features": "Fast inference, good tool use, instruction following",
            "Tool Support": "Yes"
        },
        {
            "Name": "GPT-4 Turbo",
            "Description": "OpenAI's flagship cloud model for complex agents",
            "Parameters": "Unknown",
            "Features": "Advanced reasoning, function calling, JSON mode",
            "Tool Support": "Yes, native function calling"
        },
        {
            "Name": "Claude 3 Sonnet",
            "Description": "Anthropic's balanced model for agent workflows",
            "Parameters": "Unknown",
            "Features": "Strong safety, tool use, long context",
            "Tool Support": "Yes"
        }
    ])