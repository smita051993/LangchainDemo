from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv(override=True)

llm = ChatAnthropic(model="claude-sonnet-4-6")

# Define a reusable prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}. Answer clearly and concisely."),
    ("human", "{question}")
])

# Fill in the variables and call Claude
chain = prompt | llm

response = chain.invoke({
    "domain": "Agentic AI",
    "question": "What is the difference between an agent and a chain?"
})

print(response.content)