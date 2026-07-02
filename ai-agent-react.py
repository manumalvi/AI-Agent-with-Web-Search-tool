from langchain.agents import create_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
import requests
from dotenv import load_dotenv

load_dotenv()

# We are provinding a tool to AI Agent and Agent will search from the internet, and based on that it will respond. 
# Step 1 Set of Tools 
search_tool = DuckDuckGoSearchRun()

#results = search_tool.invoke('Top news in india today')
#print(results)

llm = ChatOllama(model="qwen2.5:latest")

# Step 2 , Pull the ReAct prompt from Langchain Hub , We are using react prompt to build the Agent , ReAct is a famous design pattern 
# prompt = hub.pull("hwchase17/react")   # Pulls the standard ReAct agent prompt. Langchain Hub is a Repo for Prompts whats y we used hwchase17 for react. 

# Step 3 : Create the ReAct agent manuall with the pulled prompt , It need LLM and Prompt to work, Prompt need tools list . 
agent = create_agent(
    model=llm,
    tools =[search_tool],
    system_prompt="You are a helpful AI agent. Use tools when needed."
)
''' OBSOLETED 
# Step 4 Wrap it with AgentExecutor , Agant executor actully does the work for Agent . Agents work is to think and plan and that will be executed by AgentExecutor. 
# We need agent and Tool , so in last step we created agent. 
agent_executor = AgentExecutor(
    agent=agent,
    tools =[search_tool],
    verbose=True    # It means what every Agent is thinking it will be shown to you.
)

# Step 5 Invoke
response = agent_executor.invoke({"input": "3 ways to reach Goa from delhi "})
print(response)

response['output']
'''

response = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "3 ways to reach Goa from delhi"
        }
    ]
})

print(response["messages"][-1].content)

