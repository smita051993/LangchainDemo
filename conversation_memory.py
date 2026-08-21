from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationChain

load_dotenv(override=True)

llm = ChatAnthropic(model='claude-sonnet-4-6', max_tokens=300)
chain = llm | StrOutputParser()
#########Without Memory#########
# # Turn 1
# print("User: My name is Ali and I love Python.")
# r1 = chain.invoke('My name is Ali and I love Python.')
# print('AI Response:', r1)
# print()

# # Turn 2 — bot has NO idea who we are
# print("User: What is my name and what do I love?")
# r2 = chain.invoke('What is my name and what do I love?')
# print('AI Response:', r2)   # Will say: "I don't know your name"


######################################################
# ## 2. With Memory — The Benefits
# 
# Conversational memory **injects past messages** into every new prompt, so the model has context.
# 
# | Without Memory | With Memory |
# |---|---|
# | Every turn is isolated | Full conversation history available |
# | Cannot answer follow-up questions | Handles "what did I just say?" |
# | No personalization | Remembers user name, preferences |
# | Feels like talking to a stranger every time | Feels like a real conversation |
# 
# > **Analogy:** Without memory = goldfish brain (forgets every 3 seconds).  
# > With memory = normal human brain (remembers what was just said).
# ## 3. Types of Memory
# 
# | Memory Type | How It Works | Best For |
# |---|---|---|
# | **BufferMemory** | Stores ALL messages | Short chats |
# | **BufferWindowMemory** | Stores last K messages only | Medium chats |
# | **SummaryMemory** | Summarizes history with LLM | Very long chats |
# | **SummaryBufferMemory** | Summary + recent messages | Long chats with detail |
# | **TokenBufferMemory** | Limits history by token count | Token-budget control |


# ---
# ### 3a. ConversationBufferMemory
# 
# **Stores every single message** — the simplest form of memory.
# 
# ```
# History stored:
#   Human: My name is Ali
#   AI:    Nice to meet you, Ali!
#   Human: I love Python
#   AI:    Great choice!
#   Human: What is my name?          <-- new message
# ```
# 
# **Pro:** Never forgets anything.  
# **Con:** History grows forever → expensive token usage for long chats.


# ✅ ConversationBufferMemory (Legacy API) — simplest way to add memory



# ''' Fixed. langchain.memory and langchain.chains were fully removed in LangChain 1.x. The cell now uses InMemoryChatMessageHistory from langchain_core — the direct replacement — with the same pattern:

# memory.add_user_message() / memory.add_ai_message() mirrors the old ConversationBufferMemory API
# memory.messages gives the full stored history (same as the old memory.chat_memory.messages)
# The chat() helper keeps the same simple call style as the old conversation.predict()'''

# memory stores the full chat history automatically
memory = ConversationBufferMemory(return_messages=True)

conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=False,   # set True to see the full prompt sent to the LLM
)

# Turn 1
r1 = conversation.predict(input='My name is Ali and I love Python.')
print('Turn 1:', r1)
print()

# Turn 2 — memory carries over automatically
r2 = conversation.predict(input='What is my name?')
print('Turn 2:', r2)   # Correctly: Ali
print()

# Turn 3
r3 = conversation.predict(input='What programming language do I love?')
print('Turn 3:', r3)   # Correctly: Python
print()

# Inspect what is stored in memory
print('--- Memory buffer (string) ---')
print(memory.buffer)
print()
print('--- Memory messages (objects) ---')
for msg in memory.chat_memory.messages:
    print(f'{msg.__class__.__name__}: {msg.content}')
