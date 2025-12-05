# worker + planner + tool use agent 
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import SystemMessage, HumanMessage
# from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from dotenv import load_dotenv, find_dotenv
import os
import uuid 
from tool import search_tool, outline_tool

if find_dotenv():
    load_dotenv()
else:
    print("NO .ENV FILE FOUND")
    exit()


class AgentState(TypedDict):
    messages: Annotated[list[dict], add_messages]
    worker_steps: int
    
    
planner_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.0)
worker_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.0)
final_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.0)

# defining tools and tool node
tools = [search_tool, outline_tool]
tool_node = ToolNode(tools)
# binding tools to the worker llm
worker_llm = worker_llm.bind_tools(tools) 

# defining the nodes 
def planner_node(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(
        content= "You are a supervisor. Review the user's request and output a numbered list of steps "
        "for the 'Worker' agent to execute. Do not act on them yourself."
    )
    messages = [system_prompt] + state["messages"]
    response = planner_llm.invoke(messages)
    response_as_human = HumanMessage(content=response.content, name="planner")
    return {"messages": [response_as_human]}

def worker_node(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(
        content= "You are a helpful assistant executing a plan.\n"
        "You have access to tools: 'search_tool' and 'outline_tool'.\n\n"
        "CRITICAL RULES:\n"
        "1. IF you need ANY external information or web data, you MUST call a tool.\n"
        "2. DO NOT answer from your own knowledge when a tool could be used.\n"
        "3. When using tools, you MUST respond with a tool call (not a normal answer).\n"
        "4. After you have gathered all information and used tools, THEN give a final text answer.\n"
    )
    
    non_system_messages = [m for m in state["messages"] if m.type != "system"]
    
    messages = [system_prompt] + non_system_messages
    response = worker_llm.invoke(messages)
    
    # print(f"\n-----WORKER THOUGHT: {response.content}-----\n")
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"-----TOOL CALL DETECTED: {response.tool_calls}-----\n")
        
    return {
        "messages": [response],
        "worker_steps": state.get("worker_steps", 0) + 1
    }
    
def final_node(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(
        content= "You are a helpful assistant. Using the plan and any tool results above, "
            "produce a final, coherent answer for the user. "
            "Do NOT call tools. Just answer in text."
    )
    non_system_messages = [m for m in state["messages"] if m.type != "system"]
    messages = [system_prompt] + non_system_messages
    response = final_llm.invoke(messages)
    return {"messages": [response]}

# defining the router node for tool use 
def router(state: AgentState) -> str:
    # capping worker steps at 3 to avoid infinte loops 
    if state.get("worker_steps", 0) >= 3:
        return "final"
    
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    else: 
        return "final"
    
# function to build agent graph 
def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("worker", worker_node)
    graph.add_node("tools", tool_node)
    graph.add_node("final", final_node)

    # defining edges 
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "worker")
    graph.add_edge("tools", "worker")
    graph.add_edge("final", END)
    graph.add_conditional_edges(
        "worker", 
        router,
        {"tools": "tools", "final": "final"}
    )
    
    memory = InMemorySaver() # adding memory to the agent
    return graph.compile(checkpointer=memory)


app = build_graph()

if __name__ == "__main__":
    while True:
        user_input = input("Enter your study goal: ")
        if user_input.strip().lower() in ("exit", "quit"):
            break
        
        thread_id = str(uuid.uuid4())
        # print(f"\n----- Starting new thread: {thread_id} -----\n")
        
        initial_state = {
            'messages': [{'role': 'user', 'content': user_input}],
            'worker_steps': 0
        }
        
        result = app.invoke(initial_state, config={"configurable":{"thread_id":thread_id, "recursion_limit": 50}})
        final_response = result["messages"][-1]
        print(f"\nFinal Response:\n{final_response.content}\n")
