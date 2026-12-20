import asyncio,sys,os,json
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
async def main():
    params=StdioServerParameters(command=sys.executable,args=['-m','patentiq.mcp_server'],env={k:v for k,v in os.environ.items() if k.startswith(('PATENTIQ_','AWS_','BEDROCK_','VLLM_'))})
    async with stdio_client(params) as (r,w):
        async with ClientSession(r,w) as session:
            await session.initialize(); print([t.name for t in (await session.list_tools()).tools]); result=await session.call_tool('search_patents',arguments={'query':'thermal sensor'}); print(result.model_dump_json(indent=2));
            if result.isError: raise RuntimeError('Tool failure')
if __name__=='__main__': asyncio.run(main())
