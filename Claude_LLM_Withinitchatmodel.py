
# %% [markdown]
# ---
# ## `init_chat_model` — Provider-Agnostic Alternative
# 
# `init_chat_model` is a **factory function** from LangChain core that returns the right LLM class based on a string — so you are not locked to any one provider.
# 
# ### ChatAnthropic vs init_chat_model
# 
# | | `ChatAnthropic` | `init_chat_model` |
# |---|---|---|
# | Import | `langchain_anthropic` | `langchain.chat_models` |
# | Provider | Anthropic only | Any provider |
# | Switch model | Rewrite import + class | Change a string |
# | Type hints | Full Anthropic-specific | Generic |
# | Best for | Single-provider projects | Multi-provider / configurable apps |
# 
# ### How it works internally
# ```
# init_chat_model('claude-sonnet-4-6', model_provider='anthropic')
#          ↓
#   returns ChatAnthropic(model='claude-sonnet-4-6')   ← same object!
# ```

# %%
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv(override=True)

# ── 1. Basic usage ──────────────────────────────────────────────────────────
llm = init_chat_model(
    model="claude-sonnet-4-6",
    model_provider="anthropic",   # tell LangChain which provider to use
    temperature=1.0,
    max_tokens=300,
)

response = llm.invoke("What is LangChain in one sentence?")
print("Claude:", response.content)
print()

# ── 2. Switch provider — only the string changes, rest of code is identical ─
#pip install langchain-openai
# llm_openai = init_chat_model(
#     model="gpt-4o",
#     model_provider="openai",
#     temperature=1.0,
# )
# response = llm_openai.invoke("What is LangChain in one sentence?")
# print("GPT-4o:", response.content)
# ── 3. Configurable model — decided at runtime ───────────────────────────────
# import os

# # Imagine this comes from a config file or environment variable
# MODEL_NAME     = os.getenv("LLM_MODEL",    "claude-sonnet-4-6")
# MODEL_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")

# dynamic_llm = init_chat_model(
#     model=MODEL_NAME,
#     model_provider=MODEL_PROVIDER,
#     max_tokens=300,
# )

# r = dynamic_llm.invoke("Name one benefit of using LangChain.")
# print(f"[{MODEL_PROVIDER}/{MODEL_NAME}]:", r.content)
# print()


# ── 4. Confirm it returns the same underlying object as ChatAnthropic ────────
# from langchain_anthropic import ChatAnthropic
# print("Type via init_chat_model :", type(llm).__name__)           # ChatAnthropic
# print("Type via ChatAnthropic   :", type(ChatAnthropic(model="claude-sonnet-4-6")).__name__)

# %%
#%pip install langchain langchain-ollama

# %%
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

# %%
