import os,json
from mcp.server.fastmcp import FastMCP
from .core import Store,Provider
mcp=FastMCP('AISX PatentIQ'); db=Store(os.getenv('PATENTIQ_DB','state/patents.db')); provider=Provider()
# Operator configures a dedicated read-only local process; never accept tenant from tool args.
p=json.loads(os.environ['PATENTIQ_MCP_PRINCIPAL'])
if p['role']!='reader': raise RuntimeError('MCP requires reader principal')
@mcp.tool()
def search_patents(query:str)->list[dict]:
    """Retrieve authorized patent evidence."""
    if len(query)>1000: raise ValueError('Query too long')
    return db.search(p,query,provider)
@mcp.tool()
def patent_relationships()->list[dict]: return db.graph(p)
if __name__=='__main__': mcp.run(transport='stdio')
