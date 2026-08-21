
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv(override=True)

# ── 1. Basic usage ──────────────────────────────────────────────────────────
llm = init_chat_model(
    model="llama3.1:8b",
    model_provider="ollama",   # tell LangChain which provider to use
    temperature=1.0,
    max_tokens=300,
)

response = llm.invoke("What is LangChain in one sentence?")
print("Claude:", response.content)
print()
