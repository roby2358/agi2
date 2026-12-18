# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp>=1.10,<2"]
# ///
"""End-to-end stdio and HTTP smoke test. Run with uv run check_mcp.py."""

import asyncio, sys, threading
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from serve import HTTPServer, Jobs, handler


async def check(port):
    command = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("mcp_server.py"))],
        env={"AGI2_PORT": str(port), "AGI2_TOKEN": "localtest"},
    )
    async with stdio_client(command) as streams, ClientSession(*streams) as session:
        await session.initialize()
        assert {t.name for t in (await session.list_tools()).tools} == {
            "generate",
            "training_status",
        }
        result = await session.call_tool("generate", {"prompt": "hello"})
        assert result.content[0].text == "hello!"
        assert not (await session.call_tool("training_status", {})).isError


if __name__ == "__main__":
    with HTTPServer(
        ("127.0.0.1", 0), handler(lambda prompt, n: prompt + "!", Jobs(), "localtest")
    ) as http:
        worker = threading.Thread(target=http.serve_forever)
        worker.start()
        try:
            asyncio.run(check(http.server_port))
        finally:
            http.shutdown()
            worker.join()
