from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv(override=True)

llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=200)


questions = [
    "What is LangChain?",
    "What is a Runnable in LangChain?",
    "What is Claude AI?",
]

responses = llm.batch(questions)

# for q, r in zip(questions, responses):
#     print(f"Q: {q}")
#     print(f"A: {r.content[:200]}")
#     print("-" * 60)

    
#  
# ## 3. `.batch()` with `max_concurrency` — Control Parallelism
# 
# Limit parallel calls to avoid rate limits.


responses = llm.batch(
    ["Explain AI", "Explain ML", "Explain DL"],
    config={"max_concurrency": 2}   # only 2 requests run at a time
)

# for r in responses:
#     print(r.content[:150])
#     print("-" * 60)


# ## 4. `.stream()` — Stream Tokens as They Generate
# print tokens as they arrive
# for chunk in llm.stream("Tell me a fun fact about space."):
#     print(chunk.content, end="", flush=True)


# ## 5. Batch on a Full Chain (Prompt + LLM)
# 
# Since both `PromptTemplate` and `ChatAnthropic` are Runnables, chain them with `|` (pipe).
# `.batch()` works on the **entire chain**.



prompt = ChatPromptTemplate.from_template("Explain {topic} in one sentence.")
chain = prompt | llm   # both are Runnables


topics = [
    {"topic": "LangChain"},
    {"topic": "Vector Databases"},
    {"topic": "RAG (Retrieval-Augmented Generation)"},
]

results = chain.batch(topics)

for t, r in zip(topics, results):
    print(f"{t["topic"]}: {r.content}")
    print("-" * 60)

    # %% [markdown]
# ## Summary
# 
# | Method | Inputs | Output | Use When |
# |---|---|---|---|
# | `.invoke()` | 1 | 1 | Single query |
# | `.batch()` | Many | Many (parallel) | Bulk processing |
# | `.stream()` | 1 | Streamed tokens | Real-time UX |
# 
# **Key rule:** Any Runnable (LLM, prompt, parser, full chain) supports all these methods.



