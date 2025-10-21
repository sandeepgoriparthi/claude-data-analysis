"""
Simple Multi-Agent Example with Claude
Basic version using core LangGraph only
"""

from dotenv import load_dotenv
from typing import TypedDict
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, START

# Load API keys
load_dotenv()

print("=" * 60)
print("Simple Multi-Agent System with Claude")
print("=" * 60)
print("\nInitializing Claude...")

model = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0
)

# ============= STATE =============
class AgentState(TypedDict):
    messages: list
    next: str

# ============= TOOLS =============

@tool
def calculator(expression: str) -> str:
    """Calculate a math expression. Example: '2 + 2' or '10 * 5'"""
    try:
        result = eval(expression)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def text_analyzer(text: str) -> str:
    """Analyze text and return word count, character count."""
    words = text.split()
    chars = len(text)
    sentences = max(1, text.count('.') + text.count('!') + text.count('?'))
    return f"Analysis - Words: {len(words)}, Characters: {chars}, Sentences: {sentences}"

# Tool registry
TOOLS = {
    "calculator": calculator,
    "text_analyzer": text_analyzer
}

# ============= TOOL EXECUTION =============

def execute_tools(tool_calls):
    """Execute tool calls and return tool messages."""
    tool_messages = []
    
    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]
        
        if tool_name in TOOLS:
            tool_func = TOOLS[tool_name]
            try:
                result = tool_func.invoke(tool_args)
                tool_messages.append(
                    ToolMessage(content=str(result), tool_call_id=tool_id)
                )
            except Exception as e:
                tool_messages.append(
                    ToolMessage(content=f"Error: {str(e)}", tool_call_id=tool_id)
                )
    
    return tool_messages

# ============= CREATE AGENTS =============

print("Creating agents...")

# Bind tools to models
math_model = model.bind_tools([calculator])
text_model = model.bind_tools([text_analyzer])

# ============= SUPERVISOR =============

def supervisor_node(state: AgentState) -> AgentState:
    """Supervisor decides which agent to use."""
    
    messages = state["messages"]
    
    system_prompt = """You are a supervisor managing a team of experts.

Your team:
- math_expert: Handles calculations and math problems (has calculator tool)
- text_expert: Analyzes text (has text_analyzer tool)

Based on the user's request, decide which expert to use.
If the task is complete, respond with "FINISH".

Respond with ONLY ONE of these words: math_expert, text_expert, or FINISH"""
    
    response = model.invoke([
        {"role": "system", "content": system_prompt}
    ] + messages)
    
    # Debug: print what we got
    print(f"  DEBUG - Response type: {type(response)}")
    print(f"  DEBUG - Response content type: {type(response.content)}")
    print(f"  DEBUG - Response content: {response.content}")
    
    # Handle different response formats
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
        # Try to convert to string
        decision = str(response.content).strip().lower()
    
    if "math" in decision:
        next_agent = "math_expert"
    elif "text" in decision:
        next_agent = "text_expert"
    else:
        next_agent = "FINISH"
    
    print(f"  🎯 Supervisor chose: {next_agent}")
    return {"messages": messages, "next": next_agent}

# ============= AGENT NODES =============

def math_agent_node(state: AgentState) -> AgentState:
    """Math agent that can use calculator."""
    print("  📊 Math expert working...")
    
    messages = state["messages"]
    system_msg = HumanMessage(content="[SYSTEM: You are a math expert. Use the calculator tool for any calculations.]")
    
    # Get response from model
    response = math_model.invoke([system_msg] + messages)
    new_messages = messages + [response]
    
    # If there are tool calls, execute them
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_messages = execute_tools(response.tool_calls)
        new_messages.extend(tool_messages)
        
        # Get final response after tool execution
        final_response = math_model.invoke([system_msg] + new_messages)
        new_messages.append(final_response)
    
    return {"messages": new_messages, "next": "supervisor"}

def text_agent_node(state: AgentState) -> AgentState:
    """Text agent that can analyze text."""
    print("  📝 Text expert working...")
    
    messages = state["messages"]
    system_msg = HumanMessage(content="[SYSTEM: You are a text analysis expert. Use the text_analyzer tool.]")
    
    # Get response from model
    response = text_model.invoke([system_msg] + messages)
    new_messages = messages + [response]
    
    # If there are tool calls, execute them
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_messages = execute_tools(response.tool_calls)
        new_messages.extend(tool_messages)
        
        # Get final response after tool execution
        final_response = text_model.invoke([system_msg] + new_messages)
        new_messages.append(final_response)
    
    return {"messages": new_messages, "next": "supervisor"}

# ============= ROUTING =============

def route_next(state: AgentState) -> str:
    """Route to next node based on supervisor decision."""
    next_step = state.get("next", "FINISH")
    
    if next_step == "math_expert":
        return "math_expert"
    elif next_step == "text_expert":
        return "text_expert"
    else:
        return END

# ============= BUILD GRAPH =============

print("Building workflow...")

workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("math_expert", math_agent_node)
workflow.add_node("text_expert", text_agent_node)

# Add edges
workflow.add_edge(START, "supervisor")
workflow.add_edge("math_expert", "supervisor")
workflow.add_edge("text_expert", "supervisor")

# Conditional routing from supervisor
workflow.add_conditional_edges(
    "supervisor",
    route_next,
    {
        "math_expert": "math_expert",
        "text_expert": "text_expert",
        END: END
    }
)

app = workflow.compile()

print("✅ System ready!\n")

# ============= USAGE =============

def ask_question(question: str):
    """Ask the system a question."""
    print(f"\n{'='*60}")
    print(f"❓ Question: {question}")
    print(f"{'='*60}")
    
    result = app.invoke({
        "messages": [HumanMessage(content=question)],
        "next": ""
    })
    
    print(f"\n{'='*60}")
    print("🤖 Final Answer:")
    print(f"{'='*60}")
    
    # Get the last message
    final_msg = result["messages"][-1]
    if hasattr(final_msg, 'content'):
        print(final_msg.content)
    else:
        print(str(final_msg))
    
    print(f"{'='*60}\n")
    
    return result

# ============= EXAMPLES =============

if __name__ == "__main__":
    print("="*60)
    print("Running Examples")
    print("="*60)
    
    # Example 1
    print("\n1️⃣ EXAMPLE 1: Math Question")
    ask_question("What is 457 times 89?")
    
    # Example 2
    print("\n2️⃣ EXAMPLE 2: Text Analysis")
    ask_question("Analyze this text: The quick brown fox jumps over the lazy dog")
    
    print("\n" + "="*60)
    print("✅ Examples complete!")
    print("="*60)
    
    # Interactive mode
    print("\n💬 Want to try your own? Uncomment below:")
    print("# while True:")
    print("#     q = input('Question (or quit): ')")
    print("#     if q.lower() == 'quit': break")
    print("#     ask_question(q)")