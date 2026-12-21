"""Optional stdio transport. Stdout belongs exclusively to MCP."""

from __future__ import annotations

import asyncio
from typing import Any

from .catalog import catalog, compute


async def serve() -> None:
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    from .._version import __version__

    server: Server[Any, Any] = Server("alphaengine", version=__version__)

    @server.list_tools()  # type: ignore[no-untyped-call,untyped-decorator]
    async def tools() -> list[types.Tool]:
        return [
            types.Tool(
                name=t["name"],
                description=f"{t['description']} Inputs: {t['inputs']}. Offline calculation.",
                inputSchema=t["inputSchema"],
                annotations=types.ToolAnnotations(
                    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
                ),
            )
            for t in catalog()
        ]

    @server.call_tool()  # type: ignore[untyped-decorator]
    async def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(compute, name, arguments)

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    try:
        asyncio.run(serve())
    except ModuleNotFoundError as exc:
        if exc.name == "mcp":
            raise SystemExit("Install the local transport with pip install 'alphaengine[mcp]'") from None
        raise


if __name__ == "__main__":
    main()
