import asyncio
from neo4j import AsyncGraphDatabase

# Neo4j connection details
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"

async def seed_data():
    driver = AsyncGraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    print("Verifying connectivity...")
    await driver.verify_connectivity()
    
    print("Seeding sample CTI data...")
    
    # Sample CTI Data: Threat Actor, Malware, Indicators (IP, Domain)
    cypher_query = """
    CREATE (a:ThreatActor {name: 'APT29', aliases: ['Cozy Bear', 'The Dukes']})
    CREATE (m:Malware {name: 'MiniDuke', type: 'Backdoor'})
    CREATE (ip:IPAddress {value: '192.168.1.100', type: 'IPv4'})
    CREATE (d:Domain {value: 'malicious-site.com'})
    
    CREATE (a)-[:USES]->(m)
    CREATE (m)-[:COMMUNICATES_WITH]->(ip)
    CREATE (m)-[:COMMUNICATES_WITH]->(d)
    
    RETURN a, m, ip, d
    """
    
    try:
        records, summary, keys = await driver.execute_query(cypher_query)
        print(f"Created {summary.counters.nodes_created} nodes and {summary.counters.relationships_created} relationships.")
    except Exception as e:
        print(f"Error seeding data: {e}")
    finally:
        await driver.close()

if __name__ == "__main__":
    asyncio.run(seed_data())
