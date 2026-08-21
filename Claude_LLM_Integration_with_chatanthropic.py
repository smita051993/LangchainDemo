# %%
import os
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv


load_dotenv(override=True)

print(os.environ.get("ANTHROPIC_API_KEY"))  # Check if it's set

# Initialize the Claude model
llm = ChatAnthropic(
    model="claude-sonnet-4-6",             # Required: model ID to use
    temperature=1.0,                       # Randomness: 0.0 = deterministic, 1.0 = default (max varies by model)
    max_tokens=4096,                       # Max tokens in response (default from model profile, fallback 4096)
    top_k=None,                            # Top-K sampling: consider only top K tokens (None = disabled)
    top_p=None,                            # Top-P sampling: nucleus sampling threshold (None = disabled)
    timeout=None,                          # Request timeout in seconds (None = no timeout)
    max_retries=2,                         # Number of retries on failed requests
    stop=None,                             # Stop sequences e.g. ["\n", "END"] (None = disabled)
    base_url=os.environ.get("BASE_URL"),  # API base URL (can also set via ANTHROPIC_API_URL env var)
    streaming=False,                       # Stream tokens as generated (False = wait for full response)
    thinking=None,                         # Extended thinking e.g. {"type": "enabled", "budget_tokens": 5000}
)
# OPENROUTER_BASE_URL='https://openrouter.ai/api'
# Send a simple message
response = llm.invoke("What is Agentic AI?")
print(response.content)
