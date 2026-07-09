from dotenv import load_dotenv
load_dotenv()

from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import MessagesState, StateGraph, END, START
from rag_tool import search_knowledge
from langchain_anthropic import ChatAnthropic


llm = ChatAnthropic(model="claude-sonnet-4-5", temperature=0)

llm = llm.bind_tools([search_knowledge])

graph = StateGraph(MessagesState)

def call_model(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

graph.add_node("agent", call_model)
graph.add_node("tools", ToolNode([search_knowledge]))

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)  # go to "tools" or END based on tool_calls
graph.add_edge("tools", "agent")

app = graph.compile()

if __name__ == "__main__":
    messages = []
    query = input("Ask a question (or 'stop' to exit): ")
    while query != "stop":
        messages.append({"role": "user", "content": query})
        result = app.invoke({"messages": messages})
        messages = result["messages"]
        print(messages[-1].content)

        query = input("Ask a question or 'stop' to exit: ")

