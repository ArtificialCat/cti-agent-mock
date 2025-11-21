import asyncio
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# Initialize Ollama LLM for tools
llm = ChatOllama(model="llama3.2", temperature=0, base_url="http://localhost:11434")

from neo4j import AsyncGraphDatabase

# Neo4j connection details
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"

@tool
async def text2cypher_tool(query: str) -> str:
    """Converts natural language query to Cypher query using Ollama and executes it against Neo4j."""
    
    # 1. Convert to Cypher
    prompt = (
        f"Translate the following natural language query into a Cypher query for a Neo4j database.\n"
        f"Query: {query}\n"
        f"Return ONLY the Cypher query, no markdown, no explanation. Do not include 'cypher' code block tags."
    )
    response = await llm.ainvoke(prompt)
    cypher_query = response.content.strip()
    
    # Clean up if LLM wraps in backticks
    if cypher_query.startswith("```"):
        cypher_query = cypher_query.strip("`").replace("cypher", "").strip()

    print(f"[Text2Cypher] Generated Cypher: {cypher_query}")

    # 2. Execute against Neo4j
    try:
        driver = AsyncGraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        await driver.verify_connectivity()
        
        records, summary, keys = await driver.execute_query(cypher_query)
        await driver.close()
        
        results = [record.data() for record in records]
        return f"[Text2Cypher] Query: {cypher_query}\nResults: {results}"
        
    except Exception as e:
        return f"[Text2Cypher] Error executing query: {str(e)}"

@tool
async def vector_retrieval_tool(query: str) -> str:
    """Retrieves relevant documents from vector database."""
    # Fast tool
    return f"[Vector] Retrieved document content for: {query}"

@tool
async def web_search_tool(query: str) -> str:
    """Performs a web search."""
    # Slow tool
    print(f"  [WebSearch] Starting search for '{query}' (approx 3s)...")
    await asyncio.sleep(3)
    return f"[WebSearch] Search results for: {query}"
