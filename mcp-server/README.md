# AlphaEngine MCP

Use `pip install "alphaengine[mcp]==3.0.0"` in the Python environment your client can launch.
Set its stdio command to `alphaengine-mcp` or the full path to that executable. No key is required.

The Python registry contains 25 tools. The [tool catalog](../docs/ALPHAENGINE_GATEWAY.md) distinguishes 22 in-memory computations from
three Python project helpers. The helpers are never registered on stdio. Review which inputs your
MCP client shares with its model provider.

Firm members can connect over Streamable HTTP at `https://aemcp.up.railway.app/mcp` using OAuth
or an organization key issued in Connect. Discover the hosted catalog dynamically. It includes
workspace actions and uses its own versioned contracts. Local calculations are free.
Solo uses curated calculations within the web app and has no hosted MCP access.
