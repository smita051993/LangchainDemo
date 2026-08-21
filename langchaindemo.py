import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

env_path=os.path.abspath(".env")
loaded=load_dotenv(env_path,override=True)
# Initialize the Claude model
llm = ChatAnthropic(model="claude-sonnet-4-6")

# Send a simple message
response = llm.invoke("What is Agentic AI?")
print(response.content)