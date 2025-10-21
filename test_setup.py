"""
Test your setup - Final Version
"""

from dotenv import load_dotenv
import os

# Load API keys
load_dotenv()

print("=" * 60)
print("Testing Your Setup")
print("=" * 60)

# Test 1: Check API Keys
print("\n1. Checking API Keys...")
anthropic_key = os.getenv("ANTHROPIC_API_KEY")
tavily_key = os.getenv("TAVILY_API_KEY")

if anthropic_key:
    print("   ✅ Anthropic API Key found")
    print(f"   Key starts with: {anthropic_key[:15]}...")
else:
    print("   ❌ Anthropic API Key NOT found")
    print("   Add ANTHROPIC_API_KEY=your-key to .env file")

if tavily_key:
    print("   ✅ Tavily API Key found")
    print(f"   Key starts with: {tavily_key[:15]}...")
else:
    print("   ❌ Tavily API Key NOT found")
    print("   Add TAVILY_API_KEY=your-key to .env file")

# Test 2: Check Required Packages
print("\n2. Checking Required Packages...")
packages = [
    "langchain_anthropic",
    "langgraph",
    "langchain_community",
    "pandas",
    "numpy"
]

all_installed = True
for package in packages:
    try:
        __import__(package)
        print(f"   ✅ {package} installed")
    except ImportError:
        print(f"   ❌ {package} NOT installed")
        all_installed = False

# Test 3: Test Claude Connection
print("\n3. Testing Claude Connection...")
if anthropic_key:
    try:
        from langchain_anthropic import ChatAnthropic
        
        model = ChatAnthropic(
            model="claude-sonnet-4-20250514",
            temperature=0
        )
        
        response = model.invoke("Say 'Hello!' in 3 words or less")
        print(f"   ✅ Claude responded: {response.content}")
        
    except Exception as e:
        print(f"   ❌ Error connecting to Claude: {str(e)}")
else:
    print("   ⏭️  Skipped (no API key)")

# Test 4: Test Tavily Search
print("\n4. Testing Tavily Search...")
if tavily_key:
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
        
        search = TavilySearchResults(max_results=1)
        results = search.invoke("test")
        print(f"   ✅ Tavily search working")
        
    except Exception as e:
        print(f"   ❌ Error with Tavily: {str(e)}")
else:
    print("   ⏭️  Skipped (no API key)")

# Summary
print("\n" + "=" * 60)
print("Setup Test Complete!")
print("=" * 60)

if anthropic_key and tavily_key and all_installed:
    print("\n🎉 Everything looks good! You're ready to go!")
    print("\nNext steps:")
    print("1. Run: python simple_example.py")
    print("2. Then: python main.py")
else:
    print("\n⚠️  Please fix the issues above before proceeding.")
    if not anthropic_key or not tavily_key:
        print("\nMake sure your .env file contains:")
        print("ANTHROPIC_API_KEY=your-key-here")
        print("TAVILY_API_KEY=your-key-here")
    if not all_installed:
        print("\nInstall missing packages:")
        print("pip install -r requirements.txt")