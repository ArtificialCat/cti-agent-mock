from typing import List, Literal
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langgraph.func import task
from src.tools import text2cypher_tool, vector_retrieval_tool, web_search_tool

# Initialize Ollama LLM
llm = ChatOllama(model="llama3.2", temperature=0, base_url="http://localhost:11434")

class SupervisorOutput(BaseModel):
    next_steps: List[Literal["text2cypher_tool", "vector_retrieval_tool", "web_search_tool", "GENERATE", "END"]] = Field(
        description="The list of tools to execute next, GENERATE if enough data is collected to answer the query, or END if the task should stop."
    )
    reasoning: str = Field(
        description="Explanation of why these steps were chosen and whether sufficient data has been collected."
    )

@task
def supervisor_task(messages: List[str], tool_outputs: List[str] = None) -> dict:
    """
    Decides which tools to use based on the conversation history and collected data.
    Returns GENERATE when enough information is collected.
    """
    last_message = messages[-1] if messages else ""
    
    # Build context from previous tool outputs
    context = ""
    if tool_outputs:
        context = f"\n\nPrevious tool outputs:\n" + "\n".join(tool_outputs)
    
    system_prompt = (
        "You are a supervisor agent managing a CTI (Cyber Threat Intelligence) research task. "
        "You have access to the following tools:\n"
        "- text2cypher_tool: Use for querying the graph database (threat actors, malware, IOCs, relationships)\n"
        "- vector_retrieval_tool: Use for semantic search in knowledge base documents\n"
        "- web_search_tool: Use for finding current threat intelligence, TTPs, or public information\n\n"
        "DECISION RULES (follow in order):\n"
        "1. IF no previous tool outputs exist: You MUST select at least one tool to gather information\n"
        "2. IF previous tool outputs contain relevant data: SELECT 'GENERATE' to create the final answer\n"
        "3. IF previous data is insufficient: Select additional tools to gather more information\n"
        "4. ONLY select 'END' if there is an error or the task cannot be completed\n\n"
        "IMPORTANT: NEVER select 'END' as the first action. Always try to gather information first.\n"
        "Tools you should consider for different queries:\n"
        "- Graph/relationship queries (e.g., actor-malware connections): text2cypher_tool\n"
        "- TTPs, procedures, how-to questions: web_search_tool + vector_retrieval_tool\n"
        "- Specific threat actor/malware details: text2cypher_tool + vector_retrieval_tool"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "User Query: {input}{context}\n\nDecide next steps.")
    ])
    
    chain = prompt | llm.with_structured_output(SupervisorOutput)
    
    try:
        result = chain.invoke({"input": last_message, "context": context})
        print(f"\n[Supervisor] Reasoning: {result.reasoning}")
        print(f"[Supervisor] Next Steps: {result.next_steps}")
        return {
            "next_steps": result.next_steps,
            "reasoning": result.reasoning
        }
    except Exception as e:
        print(f"Supervisor LLM Error: {e}")
        return {
            "next_steps": ["text2cypher_tool"],
            "reasoning": "Error in supervisor, defaulting to text2cypher"
        }

@task
async def execute_tool_task(tool_name: str, query: str) -> str:
    """
    Executes a single tool asynchronously.
    """
    if tool_name == "text2cypher_tool":
        return await text2cypher_tool.ainvoke(query)
    elif tool_name == "vector_retrieval_tool":
        return await vector_retrieval_tool.ainvoke(query)
    elif tool_name == "web_search_tool":
        return await web_search_tool.ainvoke(query)
    return f"Error: Unknown tool {tool_name}"

class ReflectionOutput(BaseModel):
    has_error: bool = Field(description="Whether there was an error in the tool outputs")
    error_type: str = Field(description="Type of error: 'cypher_error', 'empty_result', 'inappropriate_result', 'none'")
    analysis: str = Field(description="Analysis of the tool outputs and what went wrong or right")
    suggested_action: str = Field(description="Suggested next action: 'retry_text2cypher', 'modify_query', 'use_different_tool', 'success', 'end'")
    modified_query: str = Field(default="", description="If modifying query, provide the modified version")

@task
async def reflection_task(tool_outputs: List[str], original_query: str, retry_count: int = 0) -> dict:
    """
    Evaluates the tool outputs and generates feedback.
    Detects errors (especially Cypher errors) and suggests corrective actions.
    """
    if not tool_outputs:
        return {
            "feedback": "No tool outputs received.",
            "done": False,
            "has_error": True,
            "suggested_action": "retry_text2cypher",
            "message": "Error: No tools executed."
        }

    # Combine all outputs for analysis
    combined_outputs = "\n".join(tool_outputs)
    
    # Check for obvious error patterns
    has_cypher_error = "Error executing query" in combined_outputs or "Cypher" in combined_outputs and "error" in combined_outputs.lower()
    has_empty_result = "Results: []" in combined_outputs
    
    system_prompt = (
        "You are a reflection agent that evaluates tool execution results.\n"
        "Your job is to:\n"
        "1. Detect if there are errors (Cypher syntax errors, connection errors, etc.)\n"
        "2. Check if ANY tool output contains relevant data to answer the original query\n"
        "3. Suggest concrete next actions\n\n"
        "CRITICAL RULES:\n"
        "- If EVEN ONE tool returned relevant data (ignore errors from other tools), select 'success'\n"
        "- If ALL tools failed or returned no relevant data, suggest 'retry_text2cypher' or 'use_different_tool'\n"
        "- Only select 'end' after 3+ retries or unrecoverable errors\n\n"
        "Available actions:\n"
        "- 'success': At least one tool returned relevant data - we can generate an answer\n"
        "- 'retry_text2cypher': Retry the text2cypher tool (only if it's the main data source and failed)\n"
        "- 'use_different_tool': No tools returned useful data, try different tools\n"
        "- 'end': Stop processing (after max retries or unrecoverable error)\n"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", 
         "Original Query: {query}\n\n"
         "Tool Outputs:\n{outputs}\n\n"
         "Retry Count: {retry_count}\n\n"
         "Analyze the results and suggest the next action.")
    ])
    
    chain = prompt | llm.with_structured_output(ReflectionOutput)
    
    try:
        result = await chain.ainvoke({
            "query": original_query,
            "outputs": combined_outputs,
            "retry_count": retry_count
        })
        
        print(f"\n[Reflection] Analysis: {result.analysis}")
        print(f"[Reflection] Suggested Action: {result.suggested_action}")
        
        # Determine if we're done
        done = result.suggested_action in ["success", "end"] or retry_count >= 3
        
        return {
            "feedback": result.analysis,
            "done": done,
            "has_error": result.has_error,
            "suggested_action": result.suggested_action,
            "modified_query": result.modified_query,
            "message": f"Reflection: {result.analysis}"
        }
        
    except Exception as e:
        print(f"Reflection Error: {e}")
        return {
            "feedback": f"Reflection failed: {str(e)}",
            "done": True,
            "has_error": True,
            "suggested_action": "end",
            "message": "Error in reflection process"
        }

class GenerationOutput(BaseModel):
    final_answer: str = Field(description="The comprehensive final answer based on all collected information")
    sources_used: List[str] = Field(description="List of information sources that were used to generate the answer")

@task
async def generation_task(original_query: str, tool_outputs: List[str]) -> dict:
    """
    Generates a final comprehensive answer based on all collected tool outputs.
    """
    if not tool_outputs:
        return {
            "final_answer": "No information was collected to answer the query.",
            "sources_used": []
        }
    
    # Combine all tool outputs as context
    context = "\n\n".join([f"Source {i+1}:\n{output}" for i, output in enumerate(tool_outputs)])
    
    system_prompt = (
        "You are a final answer generation agent. Your job is to synthesize all collected information "
        "into a comprehensive, well-structured answer to the user's query.\n\n"
        "IMPORTANT INSTRUCTIONS:\n"
        "1. Write a DETAILED, COMPLETE answer with specific information from the sources\n"
        "2. Include all relevant names, entities, and data points mentioned in the sources\n"
        "3. Organize the answer with clear sections if needed\n"
        "4. DO NOT just write a title - write the actual content\n"
        "5. Be specific about what was found (e.g., 'APT29 uses MiniDuke malware')\n"
        "6. If data is structured (like JSON), extract and present it clearly\n\n"
        "Example of a GOOD answer:\n"
        "\"Based on the graph database query, I found the following threat actors and their associated malware:\n\n"
        "- APT29 (also known as Cozy Bear and The Dukes): This threat actor uses MiniDuke, which is a Backdoor-type malware.\"\n\n"
        "Example of a BAD answer:\n"
        "\"Threat Actors and Malware Used\" (This is just a title!)\n"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", 
         "User's Question: {query}\n\n"
         "Information Sources:\n{context}\n\n"
         "Now write a comprehensive, detailed final answer that directly addresses the user's question. "
         "Include specific details from the sources above.")
    ])
    
    chain = prompt | llm.with_structured_output(GenerationOutput)
    
    try:
        result = await chain.ainvoke({
            "query": original_query,
            "context": context
        })
        
        print(f"\n[Generation] Final Answer Generated")
        print(f"[Generation] Sources Used: {len(result.sources_used)}")
        
        return {
            "final_answer": result.final_answer,
            "sources_used": result.sources_used,
            "message": f"Final Answer: {result.final_answer}"
        }
        
    except Exception as e:
        print(f"Generation Error: {e}")
        return {
            "final_answer": f"Error generating answer: {str(e)}",
            "sources_used": [],
            "message": "Error in generation process"
        }
