from langchain.agents import create_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
import requests
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
import os

WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

# We are provinding a tool to AI Agent and Agent will search from the internet, and based on that it will respond. 
# Step 1 Set of Tools 
search_tool = DuckDuckGoSearchRun()

llm = ChatOllama(model="qwen2.5:latest")

@tool
def get_weather_data(city: str) -> str:
    """
    This function fetch the current weather data for a given city
    """
    url = f"https://api.weatherstack.com/current?query={city}&access_key={WEATHERSTACK_API_KEY}"

    response = requests.get(url)

    return response.json()
    

agent = create_agent(
    model=llm,
    tools =[search_tool,get_weather_data],
    system_prompt="You are a helpful AI agent. Use tools when needed."
)

st.set_page_config(page_title="AI Agent", page_icon="🤖")

st.title("🤖 AI Agent intigrated with Web Search and Weather Tool")
st.write("Ask anything. The agent can search the internet and access the weather tool to answer.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Ask your question...")

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            steps_box = st.expander("Agent background steps", expanded=False)
            final_answer = ""

            for step in agent.stream(
                {"messages": st.session_state.messages},
                stream_mode="updates"
            ):

                # ---------- MODEL STEP ----------
                if "model" in step:
                    messages = step["model"].get("messages", [])

                    for msg in messages:

                        # Tool selected by the LLM
                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                            for tool_call in msg.tool_calls:

                                print(f"\n🔧 Calling Tool : {tool_call['name']}")
                                print(f"📥 Tool Input  : {tool_call['args']}")

                                with steps_box:
                                    st.write(f"🔧 **Calling Tool:** `{tool_call['name']}`")
                                    st.write(f"📥 **Tool Input:** `{tool_call['args']}`")

                        # Final answer from model
                        if msg.content:
                            final_answer = msg.content

                # ---------- TOOL STEP ----------
                if "tools" in step:
                    tool_messages = step["tools"].get("messages", [])

                    for msg in tool_messages:
                        print(f"✅ Tool Completed : {msg.name}")

                        with steps_box:
                            st.write(f"✅ **Tool Completed:** `{msg.name}`")

            st.write(final_answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": final_answer
    })