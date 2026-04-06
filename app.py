import streamlit as st
import pandas as pd
from ollama_core import search_llms_ollama
from agent_core import parse_response, get_fallback_data
from ollama_utils import get_ollama_models, check_qwen_installed

st.set_page_config(page_title="AgentLens - Qwen Powered", layout="wide")

# Custom CSS for better UI
st.markdown("""
    <style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
    }
    .model-card {
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #ddd;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🔍 AgentLens - AI LLM Discovery Assistant")
st.caption("Powered by Qwen2.5-3B (Open-Source)")

# Check if Qwen is installed
if not check_qwen_installed():
    st.warning("⚠️ Qwen2.5:3b model not found in Ollama!")
    st.info("Please run this command in your terminal:\n```bash\nollama pull qwen2.5:3b\n```")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("📊 System Status")
    st.success("✅ Qwen2.5:3b is ready")
    
    st.header("📦 Local Models")
    ollama_models = get_ollama_models()
    
    if ollama_models:
        for model in ollama_models:
            with st.expander(f"🔹 {model['Name']}"):
                st.write(f"**Size:** {model['Size']}")
                st.write(f"**Family:** {model['Family']}")
                if model['Parameter Size'] != "Unknown":
                    st.write(f"**Parameters:** {model['Parameter Size']}")
    else:
        st.write("No models found")
    
    st.header("ℹ️ About")
    st.info("""
    **AgentLens** uses Qwen2.5-3B to recommend LLMs for agentic AI workflows.
    
    Features:
    - 🆓 100% Open Source
    - 🔒 Privacy-focused (runs locally)
    - ⚡ Fast inference
    - 🎯 Specialized for agent tasks
    """)

# Main content
st.header("🎯 Describe Your Agentic Workflow")

query = st.text_area(
    "What kind of agent are you building?",
    placeholder="Example: I'm building a customer support agent that can answer questions, create tickets, and escalate issues to human agents...",
    height=120
)

col1, col2, col3 = st.columns([2, 1, 2])
with col2:
    search_button = st.button("🔍 Find LLMs", use_container_width=True)

if search_button:
    if query.strip():
        with st.spinner("🧠 Qwen2.5-3B is analyzing your requirements..."):
            try:
                # Get recommendations from Qwen
                result = search_llms_ollama(query)
                
                # Check if we got a valid response
                if result and not result.startswith("Error:"):
                    df = parse_response(result)
                    
                    if not df.empty:
                        st.success(f"✅ Found {len(df)} recommended LLMs")
                        
                        # Display results in cards
                        for idx, row in df.iterrows():
                            with st.container():
                                st.markdown(f"### 🚀 {row['Name']}")
                                
                                col_desc, col_params = st.columns([3, 1])
                                with col_desc:
                                    st.markdown(f"**Description:** {row['Description']}")
                                with col_params:
                                    st.markdown(f"**Parameters:** {row['Parameters']}")
                                
                                st.markdown(f"**✨ Key Features:** {row['Features']}")
                                
                                # Tool support badge
                                if "yes" in row['Tool Support'].lower():
                                    st.markdown("🛠️ **Tool Support:** ✅ " + row['Tool Support'])
                                else:
                                    st.markdown("🛠️ **Tool Support:** " + row['Tool Support'])
                                
                                st.divider()
                        
                        # Option to view as table
                        with st.expander("📊 View as Table"):
                            st.dataframe(df, use_container_width=True)
                            
                            # Download button
                            csv = df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download as CSV",
                                data=csv,
                                file_name="llm_recommendations.csv",
                                mime="text/csv"
                            )
                    else:
                        st.warning("Could not parse the response. Showing fallback data.")
                        df = get_fallback_data()
                        st.dataframe(df, use_container_width=True)
                else:
                    st.error(f"Error from Ollama: {result}")
                    st.info("Using fallback recommendations...")
                    df = get_fallback_data()
                    st.dataframe(df, use_container_width=True)
                    
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
                st.info("💡 Make sure Ollama is running with: `ollama serve`")
    else:
        st.warning("Please describe your agentic workflow first")

# Footer
st.markdown("---")
st.caption("AgentLens - Discover the right LLM for your agentic AI needs | Powered by Open Source")