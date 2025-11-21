import asyncio
import time
from src.graph import agent_workflow

async def main():
    print("--- Starting Agentic GraphRAG (Functional API) ---")
    
    # Test Case
    initial_state = {
        "messages": ["What threat actors are in the graph database, and what malware do they use?"],
        # "messages": ["What is MiniDuke malware and which threat actor uses it?"],
        "tool_outputs": [],
        "next_step": [],
        "reflection_feedback": "",
        "retry_count": 0,
        "suggested_action": None
    }
    print(f"\nInput: {initial_state['messages'][0]}")
    
    start_time = time.time()
    
    # Run workflow in a loop until we get a final answer or reach max iterations
    state = initial_state
    max_iterations = 5
    
    for iteration in range(max_iterations):
        print(f"\n{'='*80}")
        print(f"Iteration {iteration + 1}/{max_iterations}")
        print(f"{'='*80}")
        
        result = await agent_workflow.ainvoke(state)
        
        # Check if we got a final answer
        if result.get('final_answer'):
            break
        
        # Check if we should stop
        if result.get('suggested_action') == 'end':
            print("\n[Main] Workflow suggested END, stopping.")
            break
        
        # Update state for next iteration
        state = result
        state['messages'] = initial_state['messages']  # Keep original query
    
    total_time = time.time() - start_time
    
    print(f"\n{'='*80}")
    print(f"[Execution Complete in {total_time:.2f}s after {iteration + 1} iterations]")
    print(f"{'='*80}")
    print(f"Final Messages: {result['messages']}")
    print(f"Tool Outputs: {result.get('tool_outputs')}")
    print(f"Reflection: {result.get('reflection_feedback')}")
    print(f"\n{'='*80}")
    print(f"FINAL ANSWER:\n{result.get('final_answer', 'No final answer generated')}")
    print(f"{'='*80}")
    print("--- Finished ---")

if __name__ == "__main__":
    asyncio.run(main())
