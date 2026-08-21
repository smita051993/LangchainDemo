## 6. Prompt Chaining

# Prompt chaining means the **output of one step becomes the input of the next**.

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv(override=True)

llm = ChatAnthropic(model="claude-sonnet-4-6")
parser = StrOutputParser()

# Step 1: Generate a topic summary
summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a technical educator."),
    ("human", "Summarize the topic '{topic}' in 3 bullet points.")
])

# Step 2: Turn the summary into quiz questions
quiz_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a quiz generator."),
    ("human", "Based on this summary:\n{summary}\n\nCreate 2 multiple-choice questions.")
])

# Build the chain: topic → summary → quiz
summary_chain = summary_prompt | llm | parser
quiz_chain = quiz_prompt | llm | parser

# Run Step 1
summary = summary_chain.invoke({"topic": "Agentic AI"})
print("=== Summary ===")
print(summary)

# Run Step 2 using Step 1's output
quiz = quiz_chain.invoke({"summary": summary})
print("\n=== Quiz Questions ===")
print(quiz)
