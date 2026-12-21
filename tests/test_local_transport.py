"""A real stdio client, with no account and no HTTP server."""

import asyncio
import subprocess
import sys

import numpy as np
import pytest

from alphaengine.mcp.catalog import catalog, compute, verify
from alphaengine.mcp.registry import list_mcp_tools


@pytest.mark.golden
def test_allocation_is_independent_of_annualization():
    cov = np.array([[1, 0.8, 0], [0.8, 1, 0], [0, 0, 1]]) * 0.0001
    for scale in (1, 252):
        inputs = {"cov_matrix": (cov * scale).tolist()}
        envelope = compute("risk_parity", inputs)
        assert verify(envelope, inputs)
        weights = np.array(list(envelope["result"]["weights"].values()))
        np.testing.assert_allclose(weights, [0.299254, 0.299254, 0.401492], rtol=0, atol=1e-6)
        rc = weights * (cov @ weights)
        np.testing.assert_allclose(rc / rc.sum(), 1 / 3, rtol=0, atol=2e-6)
        envelope["result"]["weight_sum"] = 2
        assert not verify(envelope, inputs)


def test_catalog_is_read_only():
    assert {item["name"] for item in catalog()} == {
        t["name"] for t in list_mcp_tools() if t["kind"] == "deterministic"
    }
    for name in ("deliver_run", "my_universe", "run_workflow", "other"):
        with pytest.raises(ValueError):
            compute(name, {})


def test_stdio_roundtrip():
    # Exercise the SDK in a fresh interpreter so core imports remain offline.
    subprocess.run([sys.executable, __file__], check=True, timeout=75)


if __name__ == "__main__":
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def session():
        params = StdioServerParameters(command=sys.executable, args=["-m", "alphaengine.mcp.stdio"])
        async with stdio_client(params) as pipes, ClientSession(*pipes) as client:
            init = await client.initialize()
            assert init.serverInfo.version == "3.0.0"
            assert len((await client.list_tools()).tools) == 22
            args = {"cov_matrix": [[1, 0], [0, 1]]}
            answer = await client.call_tool("risk_parity", args)
            assert not answer.isError and verify(answer.structuredContent, args)
            assert (await client.call_tool("risk_parity", {})).isError
            assert (await client.call_tool("deliver_run", {})).isError

    asyncio.run(asyncio.wait_for(session(), timeout=50))
