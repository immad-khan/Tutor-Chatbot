import os
from dotenv import load_dotenv

os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

# Load environment variables from .env file
load_dotenv()

from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

# ── Step 1: Initialize the LLM (your Groq brain) ─────────────────
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

# ── Step 2: Helper to create agents (mirrors the notebook) ────────
def create_agent(model, tools, system_prompt):
    return create_react_agent(
        model=model,
        tools=tools,
        prompt=system_prompt
    )

# ── Step 3: Mini Exercise 1 ───────────────────────────────────────
tutor_agent = create_agent(
    model=llm,
    tools=[],   # No tools yet
    system_prompt="You are a cheerful science tutor for beginners. Explain concepts simply with examples. Encourage curiosity!"
)

response = tutor_agent.invoke({
    "messages": [
        {"role": "user", "content": "Explain gravity simply"},
        {"role": "user", "content": "How does this apply on the Moon?"}
    ]
})

print("🔬 Tutor's Answer:")
print(response["messages"][-1].content)