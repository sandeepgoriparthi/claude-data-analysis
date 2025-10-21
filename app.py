"""
Streamlit Interface for Claude Multi-Agent Data Analysis System
Fixed Recursion Issue
"""

import streamlit as st
from dotenv import load_dotenv
from typing import TypedDict
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, END, START
from langchain_community.tools.tavily_search import TavilySearchResults
import os

# Load API keys
load_dotenv()

# Page config
st.set_page_config(
    page_title="Claude Data Analysis Assistant",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B35;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 10px;
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============= STATE & MODEL =============

class AgentState(TypedDict):
    messages: list
    next: str
    iterations: int  # Track iterations to prevent loops

@st.cache_resource
def get_model():
    """Initialize Claude model (cached)."""
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0
    )

model = get_model()

# ============= TOOLS =============

@tool
def analyze_csv(file_path: str, analysis_type: str = "summary") -> str:
    """Analyze CSV file."""
    try:
        # Check in uploads folder first
        if not os.path.exists(file_path):
            uploads_path = os.path.join("uploads", file_path)
            if os.path.exists(uploads_path):
                file_path = uploads_path
        
        df = pd.read_csv(file_path)
        
        if analysis_type == 'summary':
            result = f"📊 Dataset: {df.shape[0]} rows × {df.shape[1]} columns\n"
            result += f"Columns: {', '.join(df.columns.tolist())}\n\n"
            result += f"First 5 rows:\n{df.head().to_string()}"
            return result
            
        elif analysis_type == 'describe':
            return f"📈 Statistics:\n{df.describe().to_string()}"
            
        elif analysis_type == 'correlations':
            numeric_df = df.select_dtypes(include=[np.number])
            if numeric_df.empty:
                return "No numeric columns"
            return f"🔗 Correlations:\n{numeric_df.corr().to_string()}"
            
        elif analysis_type == 'missing_values':
            missing = df.isnull().sum()
            return f"Missing:\n{missing[missing > 0].to_string()}" if missing.sum() > 0 else "✅ No missing values"
        else:
            return "Types: summary, describe, correlations, missing_values"
            
    except Exception as e:
        return f"❌ Error: {str(e)}"

@tool
def calculate_statistics(values: list) -> str:
    """Calculate statistics."""
    try:
        arr = np.array(values, dtype=float)
        return f"Count: {len(arr)}\nMean: {np.mean(arr):.2f}\nMedian: {np.median(arr):.2f}\nStd: {np.std(arr):.2f}\nMin: {np.min(arr):.2f}\nMax: {np.max(arr):.2f}"
    except Exception as e:
        return f"❌ Error: {str(e)}"

@tool
def filter_data(file_path: str, column: str, condition: str, value: str) -> str:
    """Filter CSV data."""
    try:
        # Check in uploads folder first
        if not os.path.exists(file_path):
            uploads_path = os.path.join("uploads", file_path)
            if os.path.exists(uploads_path):
                file_path = uploads_path
        
        df = pd.read_csv(file_path)
        if column not in df.columns:
            return f"❌ Column '{column}' not found"
        
        if condition == 'equals':
            filtered = df[df[column] == value]
        elif condition == 'greater_than':
            filtered = df[df[column] > float(value)]
        elif condition == 'less_than':
            filtered = df[df[column] < float(value)]
        elif condition == 'contains':
            filtered = df[df[column].astype(str).str.contains(value, case=False)]
        else:
            return "Conditions: equals, greater_than, less_than, contains"
        
        return f"✅ Found {len(filtered)} rows:\n{filtered.head(10).to_string()}"
    except Exception as e:
        return f"❌ Error: {str(e)}"

@tool
def get_row_data(file_path: str, index: int) -> str:
    """
    Get data from a specific row by index.
    Also calculates age if 'Date of birth' column exists.
    
    Args:
        file_path: Path to CSV file
        index: Row index (0-based)
    
    Returns:
        Row data with calculated age if applicable
    """
    try:
        # Check in uploads folder first
        if not os.path.exists(file_path):
            uploads_path = os.path.join("uploads", file_path)
            if os.path.exists(uploads_path):
                file_path = uploads_path
        
        df = pd.read_csv(file_path)
        
        if index < 0 or index >= len(df):
            return f"❌ Index {index} out of range. File has {len(df)} rows (0 to {len(df)-1})"
        
        row = df.iloc[index]
        result = f"📋 Row {index} data:\n"
        
        for col in df.columns:
            result += f"{col}: {row[col]}\n"
        
        # Calculate age if Date of birth exists
        if 'Date of birth' in df.columns:
            try:
                from datetime import datetime
                dob = pd.to_datetime(row['Date of birth'])
                today = datetime.now()
                age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
                result += f"\n🎂 Calculated Age: {age} years old"
            except:
                result += f"\n⚠️ Could not calculate age"
        
        return result
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Tool setup
data_tools_list = [analyze_csv, calculate_statistics, filter_data]
DATA_TOOLS = {tool.name: tool for tool in data_tools_list}

tavily_tool = TavilySearchResults(max_results=3)
RESEARCH_TOOLS = {"tavily_search_results_json": tavily_tool}

def execute_tools(tool_calls, tool_dict):
    """Execute tools."""
    tool_messages = []
    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]
        
        if tool_name in tool_dict:
            try:
                result = tool_dict[tool_name].invoke(tool_args)
                tool_messages.append(ToolMessage(content=str(result), tool_call_id=tool_id))
            except Exception as e:
                tool_messages.append(ToolMessage(content=f"Error: {str(e)}", tool_call_id=tool_id))
    return tool_messages

data_model = model.bind_tools(data_tools_list)
research_model = model.bind_tools([tavily_tool])

# ============= AGENTS =============

def supervisor_node(state: AgentState) -> AgentState:
    """Supervisor with iteration limit."""
    messages = state["messages"]
    iterations = state.get("iterations", 0)
    
    # Force finish after 5 iterations
    if iterations >= 5:
        return {"messages": messages, "next": "FINISH", "iterations": iterations}
    
    # Check if we already have tool results - if so, go to finish
    has_tool_results = any(isinstance(msg, ToolMessage) for msg in messages[-3:])
    if has_tool_results:
        return {"messages": messages, "next": "FINISH", "iterations": iterations}
    
    system_prompt = """You are a supervisor. Analyze the conversation.

If you see tool results or completed analysis, respond with "FINISH".
Otherwise, decide which agent to use:
- data_analyst: for CSV/data questions
- researcher: for web search

Respond with ONE word: data_analyst, researcher, or FINISH"""
    
    response = model.invoke([{"role": "system", "content": system_prompt}] + messages)
    
    if isinstance(response.content, list):
        if len(response.content) > 0:
            if isinstance(response.content[0], dict):
                decision = str(response.content[0].get("text", "")).strip().lower()
            else:
                decision = str(response.content[0]).strip().lower()
        else:
            decision = "finish"
    elif isinstance(response.content, str):
        decision = response.content.strip().lower()
    else:
        decision = str(response.content).strip().lower()
    
    if "data" in decision or "analyst" in decision:
        next_agent = "data_analyst"
    elif "research" in decision:
        next_agent = "researcher"
    else:
        next_agent = "FINISH"
    
    return {"messages": messages, "next": next_agent, "iterations": iterations + 1}

def data_analyst_node(state: AgentState) -> AgentState:
    """Data analyst."""
    messages = state["messages"]
    iterations = state.get("iterations", 0)
    
    system_msg = HumanMessage(content="[SYSTEM: You are a data analyst. Use tools once to analyze, then provide final answer.]")
    
    response = data_model.invoke([system_msg] + messages)
    new_messages = messages + [response]
    
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_messages = execute_tools(response.tool_calls, DATA_TOOLS)
        new_messages.extend(tool_messages)
        
        # Get final answer after tools
        final_response = data_model.invoke([system_msg] + new_messages + [
            HumanMessage(content="Based on the tool results above, provide your final answer.")
        ])
        new_messages.append(final_response)
    
    return {"messages": new_messages, "next": "FINISH", "iterations": iterations}

def researcher_node(state: AgentState) -> AgentState:
    """Researcher."""
    messages = state["messages"]
    iterations = state.get("iterations", 0)
    
    system_msg = HumanMessage(content="[SYSTEM: You are a researcher. Search once, then provide final answer.]")
    
    response = research_model.invoke([system_msg] + messages)
    new_messages = messages + [response]
    
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_messages = execute_tools(response.tool_calls, RESEARCH_TOOLS)
        new_messages.extend(tool_messages)
        
        # Get final answer after tools
        final_response = research_model.invoke([system_msg] + new_messages + [
            HumanMessage(content="Based on the search results above, provide your final answer.")
        ])
        new_messages.append(final_response)
    
    return {"messages": new_messages, "next": "FINISH", "iterations": iterations}

def route_next(state: AgentState) -> str:
    """Route."""
    next_step = state.get("next", "FINISH")
    if next_step == "data_analyst":
        return "data_analyst"
    elif next_step == "researcher":
        return "researcher"
    else:
        return END

# Build graph
@st.cache_resource
def build_graph():
    """Build the agent graph (cached)."""
    workflow = StateGraph(AgentState)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("data_analyst", data_analyst_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_edge(START, "supervisor")
    workflow.add_edge("data_analyst", "supervisor")
    workflow.add_edge("researcher", "supervisor")
    workflow.add_conditional_edges("supervisor", route_next, {
        "data_analyst": "data_analyst",
        "researcher": "researcher",
        END: END
    })
    return workflow.compile()

app = build_graph()

# ============= STREAMLIT UI =============

st.markdown('<h1 class="main-header">🤖 Claude Data Analysis Assistant</h1>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("📂 Upload CSV File")
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file:
        # Save uploaded file
        file_path = os.path.join("uploads", uploaded_file.name)
        os.makedirs("uploads", exist_ok=True)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        st.success(f"✅ Uploaded: {uploaded_file.name}")
        
        # Preview data
        df = pd.read_csv(file_path)
        st.write("**Preview:**")
        st.dataframe(df.head(3), use_container_width=True)
        st.write(f"📊 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    st.markdown("---")
    st.header("ℹ️ About")
    st.write("AI-powered data analysis with:")
    st.write("- 📊 **Data Analyst**: CSV analysis")
    st.write("- 🔍 **Researcher**: Web search")

# Main area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("💬 Ask a Question")
    
    # Quick examples
    if uploaded_file:
        st.write("**Quick Examples:**")
        example_buttons = st.columns(3)
        
        with example_buttons[0]:
            if st.button("📊 Analyze Data"):
                st.session_state.query = f"Analyze {uploaded_file.name} and show summary"
        
        with example_buttons[1]:
            if st.button("📈 Statistics"):
                st.session_state.query = f"Show statistics for {uploaded_file.name}"
        
        with example_buttons[2]:
            if st.button("🔍 Web Search"):
                st.session_state.query = "Latest data analysis trends"
    
    # Query input
    query = st.text_area(
        "Enter your question:",
        value=st.session_state.get('query', ''),
        height=100,
        placeholder="e.g., Analyze people-100.csv and show key insights..."
    )
    
    if st.button("🚀 Run Analysis", type="primary"):
        if query:
            with st.spinner("🤖 AI agents working..."):
                try:
                    # Run analysis with config
                    result = app.invoke(
                        {
                            "messages": [HumanMessage(content=query)],
                            "next": "",
                            "iterations": 0
                        },
                        config={"recursion_limit": 10}
                    )
                    
                    # Display result
                    final_msg = result["messages"][-1]
                    answer = final_msg.content if hasattr(final_msg, 'content') else str(final_msg)
                    
                    st.markdown('<div class="success-box">', unsafe_allow_html=True)
                    st.markdown("### 🤖 Answer:")
                    st.markdown(answer)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            st.warning("⚠️ Please enter a question!")

with col2:
    st.header("📋 Recent Files")
    if os.path.exists("uploads"):
        files = os.listdir("uploads")
        if files:
            for file in files:
                st.write(f"📄 {file}")
        else:
            st.info("No files uploaded yet")
    else:
        st.info("No files uploaded yet")

# Footer
st.markdown("---")
st.markdown("**Powered by Claude AI & LangGraph** | Built with Streamlit")