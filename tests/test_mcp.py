"""Real protocol test when optional MCP SDK is installed."""
import asyncio
import json
import os
import sys
import pytest

mcp = pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from tensorpath.store import save_trace
from test_tensorpath import sample


def test_stdio_roundtrip(tmp_path):
    save_trace(tmp_path, sample())
    import torch
    from tensorpath import capture_forward
    capture_forward(torch.nn.ReLU(), tmp_path, "operators", args=(torch.ones(2),), operator_trace=True)
    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "tensorpath.server", "--root", str(tmp_path), "--reports", str(tmp_path), "--project", str(tmp_path)], env=dict(os.environ))
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert len(tools.tools) == 10
                assert {"trace_operators", "tensor_dataflow"} <= {t.name for t in tools.tools}
                legacy = await session.call_tool("trace_operators", {"trace": "demo"})
                assert json.loads(legacy.content[0].text)["coverage"]["status"] == "not_captured"
                result = await session.call_tool("list_traces", {})
                assert not result.isError
                assert json.loads(result.content[0].text)["items"] == [{"trace_id": "demo"}, {"trace_id": "operators"}]
                ops = await session.call_tool("trace_operators", {"trace": "operators", "limit": 1})
                data = json.loads(ops.content[0].text)
                assert data["items"][0]["name"] == "aten.relu.default"
                refs = await session.call_tool("tensor_dataflow", {"trace": "operators", "section": "uses"})
                assert json.loads(refs.content[0].text)["total"] == 2
                vis = await session.call_tool("visualize_execution", {"trace":"demo"})
                assert not vis.isError
                assert os.path.isfile(json.loads(vis.content[0].text)["path"])
                mixed = await session.call_tool("visualize_execution", {"trace": "operators", "include": ["demo"]})
                payload = json.loads(mixed.content[0].text)
                assert payload["operator_coverage"]["operators"]["status"] == "complete"
                assert payload["operator_coverage"]["demo"]["status"] == "not_captured"
                discovery = await session.call_tool("discover_project", {})
                assert not discovery.isError
                assert "items" in json.loads(discovery.content[0].text)
                invalid = await session.call_tool("inspect_model", {"trace": "../secret"})
                assert "error" in json.loads(invalid.content[0].text)
    asyncio.run(asyncio.wait_for(run(), timeout=30))
