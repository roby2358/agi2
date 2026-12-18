# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp>=1.10,<2"]
# ///
"""Stdio MCP interface to a local AGI2 server."""

import os, json
from http.client import HTTPConnection
from mcp.server.fastmcp import FastMCP

server = FastMCP("agi2")


def request(path, **payload):
    conn = HTTPConnection("127.0.0.1", int(os.getenv("AGI2_PORT", "8123")), timeout=120)
    try:
        conn.request(
            "POST",
            path,
            json.dumps(payload),
            {
                "Authorization": "Bearer " + os.environ["AGI2_TOKEN"],
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        body = json.loads(response.read())
        if response.status != 200:
            raise ValueError(body["error"])
        return body
    finally:
        conn.close()


@server.tool()
def generate(prompt: str, max_tokens: int = 16) -> str:
    """Return the prompt and its greedy model continuation."""
    return request("/generate", prompt=prompt, max_tokens=max_tokens)["text"]


@server.tool()
def training_status() -> dict:
    """Read the state of the server's training subprocess."""
    return request("/training/status")


if os.getenv("AGI2_ALLOW_TRAINING") == "1":

    @server.tool()
    def start_training() -> dict:
        """Start the training job configured at server startup."""
        return request("/training/start")

    @server.tool()
    def stop_training() -> dict:
        """Terminate the job, losing any unsaved progress."""
        return request("/training/stop")


if __name__ == "__main__":
    server.run(transport="stdio")
