## 9. Creating a Full Agent

# A complete agent with system role, tools, memory, and reasoning:
#pip install wikipedia

from langchain_anthropic import ChatAnthropic
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv(override=True)

llm = ChatAnthropic(model="claude-sonnet-4-6")

# Tools
tools = [
    DuckDuckGoSearchRun(),
    WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
]

# Prompt with memory placeholder
# prompt = ChatPromptTemplate.from_messages([
#     ("system", """You are an intelligent research assistant.
#     You have access to web search and Wikipedia.
#     Always think step by step before answering.
#     Be concise and cite your sources."""),
#     MessagesPlaceholder(variable_name="chat_history"),
#     ("human", "{input}"),
#     ("placeholder", "{agent_scratchpad}")
# ])

# Build agent
agent = create_agent(llm, tools, system_prompt="You are a helpful AI assistant. Use tools when needed.")
# agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Conversation with memory
chat_history = []

def run_agent(user_input):

    messages = chat_history + [

        HumanMessage(content=user_input)

    ]

    result = agent.invoke({

        "messages": messages

    })

    chat_history.append(

        HumanMessage(content=user_input)

    )

    chat_history.append(

        result["messages"][-1]

    )

    return result["messages"][-1].content

 # Test the agent
print(run_agent("What is LangChain and who created it?"))
print(run_agent("How does it compare to AutoGen?"))
