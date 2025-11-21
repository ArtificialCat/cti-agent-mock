import asyncio
from langgraph.func import entrypoint
from src.state import AgentState
from src.tasks import supervisor_task, execute_tool_task, reflection_task, generation_task

@entrypoint()
async def agent_workflow(state: AgentState) -> dict:
    """
    Main workflow using LangGraph Functional API.
    Flow: Supervisor → Tools → Reflection → Supervisor (evaluate) → Generation → END
    """
    messages = state.get('messages', [])
    retry_count = state.get('retry_count', 0)
    suggested_action = state.get('suggested_action', None)
    tool_outputs = state.get('tool_outputs', [])
    
    # Handle retry actions from previous reflection
    if suggested_action and suggested_action not in ['success', None]:
        print(f"\n[Workflow] Handling suggested action: {suggested_action}")
        
        if suggested_action == 'retry_text2cypher' and retry_count < 3:
            # Retry text2cypher with the original or modified query
            current_query = messages[0]  # Original query
            new_outputs = [await execute_tool_task('text2cypher_tool', current_query)]
            
            # Run reflection again
            all_outputs = tool_outputs + new_outputs
            reflection_result = await reflection_task(all_outputs, current_query, retry_count + 1)
            
            # Check if we should now generate
            if reflection_result.get('suggested_action') == 'success':
                # Enough data, ask supervisor to decide
                supervisor_result = await supervisor_task(messages, all_outputs)
                
                if 'GENERATE' in supervisor_result['next_steps']:
                    gen_result = await generation_task(current_query, all_outputs)
                    return {
                        "messages": messages + [gen_result['message']],
                        "tool_outputs": all_outputs,
                        "final_answer": gen_result['final_answer'],
                        "retry_count": retry_count + 1,
                        "suggested_action": "success"
                    }
            
            return {
                "messages": messages + [reflection_result['message']],
                "tool_outputs": all_outputs,
                "reflection_feedback": reflection_result['feedback'],
                "retry_count": retry_count + 1,
                "suggested_action": reflection_result.get('suggested_action', 'end')
            }
        
        elif suggested_action == 'use_different_tool' and retry_count < 3:
            # Ask supervisor to select different tools
            print("[Workflow] Asking supervisor to select different tools...")
            current_query = messages[0]
            supervisor_result = await supervisor_task(messages, tool_outputs)
            next_steps = supervisor_result['next_steps']
            
            if 'GENERATE' in next_steps or 'END' in next_steps:
                # If supervisor says to generate or end, do it
                if 'GENERATE' in next_steps and tool_outputs:
                    gen_result = await generation_task(current_query, tool_outputs)
                    return {
                        "messages": messages + [gen_result['message']],
                        "tool_outputs": tool_outputs,
                        "final_answer": gen_result['final_answer'],
                        "retry_count": retry_count + 1,
                        "suggested_action": "success"
                    }
                return {
                    "messages": messages + ["Insufficient data to answer query."],
                    "retry_count": retry_count,
                    "suggested_action": "end"
                }
            
            # Execute different tools
            tool_futures = [execute_tool_task(tool, current_query) for tool in next_steps]
            new_tool_outputs = await asyncio.gather(*tool_futures)
            all_outputs = tool_outputs + list(new_tool_outputs)
            
            # Re-run reflection
            reflection_result = await reflection_task(all_outputs, current_query, retry_count + 1)
            
            if reflection_result.get('suggested_action') == 'success':
                supervisor_result_2 = await supervisor_task(messages, all_outputs)
                if 'GENERATE' in supervisor_result_2['next_steps']:
                    gen_result = await generation_task(current_query, all_outputs)
                    return {
                        "messages": messages + [gen_result['message']],
                        "tool_outputs": all_outputs,
                        "final_answer": gen_result['final_answer'],
                        "retry_count": retry_count + 1,
                        "suggested_action": "success"
                    }
            
            return {
                "messages": messages + [reflection_result['message']],
                "tool_outputs": all_outputs,
                "reflection_feedback": reflection_result['feedback'],
                "retry_count": retry_count + 1,
                "suggested_action": reflection_result.get('suggested_action', 'end')
            }
        
        elif suggested_action == 'end' or retry_count >= 3:
            return {
                "messages": messages + ["Max retries reached or unrecoverable error."],
                "retry_count": retry_count,
                "suggested_action": "end"
            }
    
    # 1. Supervisor Step - decide which tools to use or if we should generate
    supervisor_result = await supervisor_task(messages, tool_outputs)
    next_steps = supervisor_result['next_steps']
    
    # Check if supervisor wants to generate final answer
    if "GENERATE" in next_steps:
        print("\n[Workflow] Supervisor decided to GENERATE final answer")
        current_query = messages[0]
        gen_result = await generation_task(current_query, tool_outputs)
        
        return {
            "messages": messages + [gen_result['message']],
            "tool_outputs": tool_outputs,
            "final_answer": gen_result['final_answer'],
            "reflection_feedback": f"Generated from {len(tool_outputs)} sources",
            "retry_count": retry_count,
            "suggested_action": "success"
        }
    
    if "END" in next_steps:
        return {"messages": messages + ["Process ended by supervisor."]}
        
    # 2. Tool Execution Step (Parallel)
    current_query = messages[0]  # Original user query
    tool_futures = [execute_tool_task(tool, current_query) for tool in next_steps]
    
    # Wait for all tools to complete
    new_tool_outputs = await asyncio.gather(*tool_futures)
    all_tool_outputs = tool_outputs + list(new_tool_outputs)
    
    # 3. Reflection Step - analyze results and suggest actions
    reflection_result = await reflection_task(all_tool_outputs, current_query, retry_count)
    
    # 4. Check if reflection says we have enough data - re-run supervisor
    if reflection_result.get('suggested_action') == 'success':
        print("\n[Workflow] Reflection indicates success, consulting supervisor for generation...")
        supervisor_result_2 = await supervisor_task(messages, all_tool_outputs)
        
        if 'GENERATE' in supervisor_result_2['next_steps']:
            gen_result = await generation_task(current_query, all_tool_outputs)
            return {
                "messages": messages + [gen_result['message']],
                "tool_outputs": all_tool_outputs,
                "final_answer": gen_result['final_answer'],
                "reflection_feedback": reflection_result['feedback'],
                "retry_count": retry_count,
                "suggested_action": "success"
            }
    
    # Update state with reflection feedback
    new_messages = messages + [reflection_result['message']]
    
    return {
        "messages": new_messages,
        "tool_outputs": all_tool_outputs,
        "reflection_feedback": reflection_result['feedback'],
        "retry_count": retry_count,
        "suggested_action": reflection_result.get('suggested_action', 'end')
    }
