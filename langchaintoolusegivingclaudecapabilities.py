## 8. Tool Use — Giving Claude Capabilities

# Tools let Claude take real actions: search the web, run code, query databases, etc.
#python -m pip install -U langchain-community (INtsallation)
#python -m pip show langchain-community (check installation)
#pip install -U ddgs
from langchain_anthropic import ChatAnthropic
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv(override=True)

llm = ChatAnthropic(model="claude-sonnet-4-6")

# Define tools available to the agent
tools = [DuckDuckGoSearchRun()]

# Agent prompt
# prompt = ChatPromptTemplate.from_messages([
#     ("system", "You are a helpful assistant. Use tools when needed."),
#     ("human", "{input}"),
#     ("placeholder", "{agent_scratchpad}")
# ])

# Create the agent-old version code
# agent = create_tool_calling_agent(llm, tools, prompt)
# agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# new way to create agent

agent=create_agent(model=llm, tools=tools, system_prompt="You are a helpful AI assistant")

# Run the agent with a real-world question
result = agent.invoke({
    "user": "What is the latest news about Agentic AI in 2026?"
})

print(result["messages"][-1].content)


# **What's happening:**
# - Claude receives the question
# - It decides it needs to search the web
# - It calls `DuckDuckGoSearchRun` with a search query
# - It reads the results and formulates a final answer
# - `verbose=True` shows the agent's thinking process step by step

