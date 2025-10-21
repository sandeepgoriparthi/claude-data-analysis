"""
LangGraph Multi-Agent Data Analysis System with Claude
Final Clean Version
"""

from dotenv import load_dotenv
from typing import TypedDict
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, END, START
from langchain_community.tools.tavily_search import TavilySearchResults

# Load API keys
load_dotenv()

print("=" * 60)
print("Claude Multi-Agent Data Analysis System")
print("=" * 60)
print("\nInitializing...")

model = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0
)

# ============= STATE =============
class AgentState(TypedDict):
    messages: list
    next: str

# ============= DATA ANALYSIS TOOLS =============

@tool
def analyze_csv(file_path: str, analysis_type: str = "summary") -> str:
    """
    Analyze CSV file. 
    
    Args:
        file_path: Path to CSV file (e.g., 'data.csv')
        analysis_type: Type of analysis - 'summary', 'describe', 'correlations', 'missing_values'
    
    Returns:
        Analysis results
    """
    try:
        df = pd.read_csv(file_path)
        
        if analysis_type == 'summary':
            result = f"📊 Dataset Overview:\n"
            result += f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n"
            result += f"Columns: {', '.join(df.columns.tolist())}\n\n"
            result += f"First 5 rows:\n{df.head().to_string()}\n\n"
            result += f"Data types:\n{df.dtypes.to_string()}"
            return result
            
        elif analysis_type == 'describe':
            return f"📈 Statistical Summary:\n{df.describe().to_string()}"
            
        elif analysis_type == 'correlations':
            numeric_df = df.select_dtypes(include=[np.number])
            if numeric_df.empty:
                return "⚠️ No numeric columns found for correlation analysis"
            return f"🔗 Correlations:\n{numeric_df.corr().to_string()}"
            
        elif analysis_type == 'missing_values':
            missing = df.isnull().sum()
            if missing.sum() == 0:
                return "✅ No missing values found"
            return f"❌ Missing Values:\n{missing[missing > 0].to_string()}"
        else:
            return "Available types: summary, describe, correlations, missing_values"
            
    except FileNotFoundError:
        return f"❌ Error: File '{file_path}' not found. Make sure it's in the same folder."
    except Exception as e:
        return f"❌ Error: {str(e)}"

@tool
def calculate_statistics(values: list) -> str:
    """
    Calculate descriptive statistics from a list of numbers.
    
    Args:
        values: List of numeric values
    
    Returns:
        Statistical summary
    """
    try:
        arr = np.array(values, dtype=float)
        stats = f"📊 Statistics:\n"
        stats += f"Count: {len(arr)}\n"
        stats += f"Mean: {np.mean(arr):.2f}\n"
        stats += f"Median: {np.median(arr):.2f}\n"
        stats += f"Std Dev: {np.std(arr):.2f}\n"
        stats += f"Min: {np.min(arr):.2f}\n"
        stats += f"Max: {np.max(arr):.2f}\n"
        stats += f"Range: {np.max(arr) - np.min(arr):.2f}"
        return stats
    except Exception as e:
        return f"❌ Error: {str(e)}"

@tool
def filter_data(file_path: str, column: str, condition: str, value: str) -> str:
    """
    Filter CSV data based on conditions.
    
    Args:
        file_path: Path to CSV file
        column: Column name to filter on
        condition: Condition - 'equals', 'greater_than', 'less_than', 'contains'
        value: Value to compare against
    
    Returns:
        Filtered data results
    """
    try:
        df = pd.read_csv(file_path)
        if column not in df.columns:
            return f"❌ Column '{column}' not found. Available columns: {df.columns.tolist()}"
        
        if condition == 'equals':
            filtered = df[df[column] == value]
        elif condition == 'greater_than':
            filtered = df[df[column] > float(value)]
        elif condition == 'less_than':
            filtered = df[df[column] < float(value)]
        elif condition == 'contains':
            filtered = df[df[column].astype(str).str.contains(value, case=False)]
        else:
            return "Available conditions: equals, greater_than, less_than, contains"
        
        result = f"✅ Found {len(filtered)} rows matching criteria:\n"
        result += filtered.head(10).to_string()
        if len(filtered) > 10:
            result += f"\n... and {len(filtered) - 10} more rows"
        return result
    except Exception as e:
        return f"❌ Error: {str(e)}"

# ============= TOOL REGISTRY =============

print("Setting up tools...")

# Data analysis tools
data_tools_list = [analyze_csv, calculate_statistics, filter_data]
DATA_TOOLS = {tool.name: tool for tool in data_tools_list}

# Research tools
tavily_tool = TavilySearchResults(max_results=3)
RESEARCH_TOOLS = {"tavily_search_results_json": tavily_tool}

# ============= TOOL EXECUTION =============

def execute_tools(tool_calls, tool_dict):
    """Execute tool calls and return tool messages."""
    tool_messages = []
    
    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]
        
        if tool_name in tool_dict:
            tool_func = tool_dict[tool_name]
            try:
                result = tool_func.invoke(tool_args)
                tool_messages.append(
                    ToolMessage(content=str(result), tool_call_id=tool_id)
                )
            except Exception as e:
                tool_messages.append(
                    ToolMessage(content=f"Error executing {tool_name}: {str(e)}", tool_call_id=tool_id)
                )
    
    return tool_messages

# ============= CREATE MODELS WITH TOOLS =============

print("Creating agents...")

data_model = model.bind_tools(data_tools_list)
research_model = model.bind_tools([tavily_tool])

# ============= SUPERVISOR =============

def supervisor_node(state: AgentState) -> AgentState:
    """Supervisor routes to appropriate agent based on the task."""
    
    messages = state["messages"]
    
    system_prompt = """You are a supervisor managing a team of data analysis experts.

Your team:
- data_analyst: Expert at analyzing CSV files, calculating statistics, and filtering data
- researcher: Expert at searching the web for information, trends, and benchmarks

Based on the user's request, decide which agent should handle the task:
- Use data_analyst for: CSV analysis, statistics, data filtering, numerical calculations
- Use researcher for: web searches, industry trends, current information, benchmarks

If the task is complete and you have a final answer, respond with "FINISH".

Respond with ONLY ONE word: data_analyst, researcher, or FINISH"""
    
    response = model.invoke([
        {"role": "system", "content": system_prompt}
    ] + messages)
    
    # Handle different response formats from Claude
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
    
    # Determine next agent
    if "data" in decision or "analyst" in decision:
        next_agent = "data_analyst"
    elif "research" in decision:
        next_agent = "researcher"
    else:
        next_agent = "FINISH"
    
    print(f"  🎯 Supervisor decision: {next_agent}")
    return {"messages": messages, "next": next_agent}

# ============= AGENT NODES =============

def data_analyst_node(state: AgentState) -> AgentState:
    """Data analyst agent - handles data analysis tasks."""
    print("  📊 Data analyst working...")
    
    messages = state["messages"]
    system_msg = HumanMessage(content="[SYSTEM: You are an expert data analyst. Use the available tools to analyze CSV files, calculate statistics, and filter data. Provide clear insights and actionable recommendations.]")
    
    # Get response from model
    response = data_model.invoke([system_msg] + messages)
    new_messages = messages + [response]
    
    # Execute tools if the model called any
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"    🔧 Using {len(response.tool_calls)} tool(s)...")
        tool_messages = execute_tools(response.tool_calls, DATA_TOOLS)
        new_messages.extend(tool_messages)
        
        # Get final response after tool execution
        final_response = data_model.invoke([system_msg] + new_messages)
        new_messages.append(final_response)
    
    return {"messages": new_messages, "next": "supervisor"}

def researcher_node(state: AgentState) -> AgentState:
    """Researcher agent - handles web research tasks."""
    print("  🔍 Researcher working...")
    
    messages = state["messages"]
    system_msg = HumanMessage(content="[SYSTEM: You are an expert researcher. Search for relevant information online and provide insights with proper citations and sources.]")
    
    # Get response from model
    response = research_model.invoke([system_msg] + messages)
    new_messages = messages + [response]
    
    # Execute tools if the model called any
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"    🔧 Searching the web...")
        tool_messages = execute_tools(response.tool_calls, RESEARCH_TOOLS)
        new_messages.extend(tool_messages)
        
        # Get final response after tool execution
        final_response = research_model.invoke([system_msg] + new_messages)
        new_messages.append(final_response)
    
    return {"messages": new_messages, "next": "supervisor"}

# ============= ROUTING =============

def route_next(state: AgentState) -> str:
    """Route to next node based on supervisor decision."""
    next_step = state.get("next", "FINISH")
    
    if next_step == "data_analyst":
        return "data_analyst"
    elif next_step == "researcher":
        return "researcher"
    else:
        return END

# ============= BUILD GRAPH =============

print("Building workflow...")

workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("data_analyst", data_analyst_node)
workflow.add_node("researcher", researcher_node)

# Add edges
workflow.add_edge(START, "supervisor")
workflow.add_edge("data_analyst", "supervisor")
workflow.add_edge("researcher", "supervisor")

# Add conditional routing from supervisor
workflow.add_conditional_edges(
    "supervisor",
    route_next,
    {
        "data_analyst": "data_analyst",
        "researcher": "researcher",
        END: END
    }
)

# Compile the graph
app = workflow.compile()

print("✅ System ready!\n")

# ============= USAGE FUNCTION =============

def run_analysis(question: str):
    """
    Run a data analysis query through the multi-agent system.
    
    Args:
        question: The user's question or request
    
    Returns:
        Complete conversation result
    """
    print(f"\n{'='*60}")
    print(f"❓ Query: {question}")
    print(f"{'='*60}")
    
    result = app.invoke({
        "messages": [HumanMessage(content=question)],
        "next": ""
    })
    
    print(f"\n{'='*60}")
    print("🤖 Final Answer:")
    print(f"{'='*60}")
    
    # Extract and display final message
    final_msg = result["messages"][-1]
    if hasattr(final_msg, 'content'):
        print(final_msg.content)
    else:
        print(str(final_msg))
    
    print(f"{'='*60}\n")
    
    return result

# ============= EXAMPLE USAGE =============

if __name__ == "__main__":
    print("="*60)
    print("System Ready!")
    print("="*60)
    
    print("\n📚 Example Usage:")
    print("-"*60)
    print("""
# Example 1: Analyze a CSV file
run_analysis("Analyze sample_data.csv and show me a summary")

# Example 2: Get statistics
run_analysis("Calculate statistics for the revenue column in sample_data.csv")

# Example 3: Filter data
run_analysis("Show me all Electronics products from sample_data.csv")

# Example 4: Web research
run_analysis("What are the latest trends in data analysis for 2025?")

# Example 5: Combined analysis
run_analysis("Analyze sample_data.csv and compare the findings with industry benchmarks")
    """)
    
    print("\n💡 To run an example, uncomment one of these:")
    print("-"*60)
    print("# run_analysis('Analyze sample_data.csv and show me a summary')")
    print("# run_analysis('What are current trends in data science?')")
    
    print("\n📂 Files:")
    print("-"*60)
    print("Place your CSV files in the same folder as this script")
    print("Example: sample_data.csv is already included")
    
    print("\n" + "="*60)
    print("Ready to analyze data!")
    print("="*60)
    
    # Uncomment below to run an example:
    run_analysis("Analyze sample_data.csv and show me a summary")