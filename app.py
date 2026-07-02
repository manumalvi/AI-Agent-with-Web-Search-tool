import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_ollama import ChatOllama


load_dotenv()

st.set_page_config(page_title="AI Search Agent", page_icon="🤖")

st.title("🤖 AI Agent with Web Search")
st.write("Ask anything. The agent can search the internet and answer.")

@st.cache_resource
def load_agent():
    search_tool = DuckDuckGoSearchRun()

    llm = ChatOllama(model="qwen2.5:latest")

    agent = create_agent(
        model=llm,
        tools=[search_tool],
        system_prompt="You are a helpful AI agent. Use web search when needed."
    )

    return agent

agent = load_agent()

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
            response = agent.invoke({
            "messages": st.session_state.messages
            })

            answer = response["messages"][-1].content
            st.write(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })