import asyncio
from src.tools import text2cypher_tool

async def main():
    print("Testing text2cypher_tool...")
    # This query should probably return nothing or an error if DB is empty/down, 
    # but we want to see if it connects and tries to run Cypher.
    result = await text2cypher_tool.ainvoke("Find all nodes")
    print(result)

if __name__ == "__main__":
    asyncio.run(main())
