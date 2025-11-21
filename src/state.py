import operator
from typing import Annotated, List, TypedDict, Union, Optional

class AgentState(TypedDict):
    messages: Annotated[List[str], operator.add]
    next_step: Optional[list[str]]
    tool_output: Optional[str] # Deprecated in favor of tool_outputs for parallel
    tool_outputs: Annotated[List[str], operator.add]
    reflection_feedback: Optional[str]
    retry_count: int
    suggested_action: Optional[str]  # Action suggested by reflection (e.g., "retry_text2cypher", "modify_query")
    final_answer: Optional[str]  # Final generated answer
