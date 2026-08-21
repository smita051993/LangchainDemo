## 7. Adding Memory to Conversations

# Without memory, every message to Claude starts fresh. With memory, the agent remembers past conversation.

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv(override=True)

llm = ChatAnthropic(model="claude-sonnet-4-6")

# Maintain conversation history manually
history = []

def chat(user_input):
    history.append(HumanMessage(content=user_input))
    response = llm.invoke(history)
    history.append(AIMessage(content=response.content))
    return response.content

# Simulate a multi-turn conversation
chat("My name is Smita. I'm learning about LangChain.")
chat("I want to be GenAI Expert.")
print(chat("What did I just tell you my name was?"))

# **Key insight:** Memory is just a list of messages passed to the LLM each time. LangChain provides higher-level memory classes (`ConversationBufferMemory`, `ConversationSummaryMemory`) that manage this automatically.
