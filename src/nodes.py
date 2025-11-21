from typing import Literal, List, Annotated
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from src.state import AgentState
from src.tools import text2cypher_tool, vector_retrieval_tool, web_search_tool

# Initialize Ollama LLM
llm = ChatOllama(model="llama3.2", temperature=0, base_url="http://localhost:11434")

class SupervisorOutput(BaseModel):
    next_steps: List[Literal["text2cypher_tool", "vector_retrieval_tool", "web_search_tool", "END"]] = Field(
        description="The list of tools to execute next, or END if the task is complete."
    )

def supervisor_node(state: AgentState) -> AgentState:
    """
    Uses Ollama to decide which tools to use based on the user's request.
    """
    messages = state['messages']
    last_message = messages[-1] if messages else ""
    
    system_prompt = (
        "You are a supervisor agent managing a conversation. "
        "You have access to the following tools:\n"
        "- text2cypher_tool: Use for graph database queries, finding connections, or Cypher generation.\n"
        "- vector_retrieval_tool: Use for finding documents, semantic search, or knowledge base lookups.\n"
        "- web_search_tool: Use for finding current events, public information, or general web search.\n\n"
        "Given the user's request, decide which tools to run. "
        "You can select multiple tools if needed. "
        "If the user's request is answered or if you need to stop, select 'END'."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "{input}")
    ])
    
    # Use structured output to get the list of tools
    # Note: Ollama's structured output support varies by model version. 
    # If strict JSON mode is needed, we might need a different approach, 
    # but with_structured_output is the standard LangChain way.
    chain = prompt | llm.with_structured_output(SupervisorOutput)
    
    try:
        result = chain.invoke({"input": last_message})
        next_steps = result.next_steps
    except Exception as e:
        # Fallback if LLM fails to parse
        print(f"Supervisor LLM Error: {e}")
        next_steps = ["text2cypher_tool"] # Default fallback

    return {"next_step": next_steps}

async def tool_node(state: AgentState) -> AgentState:
    """
    Executes the selected tool.
    Expects 'next_step' to contain exactly one tool name (passed via Send).
    """
    tool_name = state['next_step'][0]
    query = state['messages'][-1]
    
    output = ""
    if tool_name == "text2cypher_tool":
        output = await text2cypher_tool.ainvoke(query)
    elif tool_name == "vector_retrieval_tool":
        output = await vector_retrieval_tool.ainvoke(query)
    elif tool_name == "web_search_tool":
        output = await web_search_tool.ainvoke(query)
    
    return {"tool_outputs": [output]}

def reflection_node(state: AgentState) -> AgentState:
    """
    Evaluates the tool outputs.
    """
    outputs = state.get('tool_outputs', [])
    
    if not outputs:
        return {
            "reflection_feedback": "No tool outputs received.",
            "next_step": ["END"]
        }

    combined_feedback = f"Received {len(outputs)} results: {outputs}"
    
    return {
        "reflection_feedback": combined_feedback,
        "next_step": ["END"],
        "messages": [f"Final Answer based on: {outputs}"]
    }
