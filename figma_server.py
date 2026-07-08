#!/usr/bin/env python3
"""
Minimal MCP server exposing a single tool: `get_figma_data`

Calls the Figma REST API directly (no npx dependency).
Auth: reads FIGMA_API_KEY from environment.
No stdout before MCP handshake; logging to stderr only.
"""

import asyncio, json, os, sys
from typing import Dict, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

from mcp import types as mcp_types
from mcp.server.lowlevel import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.server.stdio

from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.mcp_tool.conversion_utils import adk_to_mcp_tool_type

_FIGMA_API = "https://api.figma.com/v1"


def _log(msg: str) -> None:
    print(f"[figma] {msg}", file=sys.stderr)


def get_figma_data(
    file_key: str,
    node_id: Optional[str] = None,
    depth: Optional[int] = 3,
) -> Dict:
    """
    Fetch design data from a Figma file via the Figma REST API.

    Args:
        file_key: The Figma file key extracted from the URL.
                  e.g. from https://www.figma.com/design/ABC123/... → "ABC123"
        node_id:  Optional node ID to fetch a specific frame/component.
                  e.g. from ?node-id=1%3A2 → "1:2"  (URL-decode the value)
        depth:    How many levels of the document tree to return (default 3).

    Returns:
        JSON-safe dict with document structure, styles, and color metadata.
    """
    token = os.getenv("FIGMA_API_KEY", "")
    if not token:
        return {"status": "error", "message": "FIGMA_API_KEY environment variable is not set"}

    headers = {"X-Figma-Token": token}
    timeout = float(os.getenv("FIGMA_TIMEOUT_S", "15"))

    try:
        if node_id:
            # Fetch specific node(s)
            url = f"{_FIGMA_API}/files/{file_key}/nodes"
            params: Dict = {"ids": node_id, "depth": depth}
        else:
            # Fetch the entire file (trimmed to `depth` levels)
            url = f"{_FIGMA_API}/files/{file_key}"
            params = {"depth": depth}

        _log(f"GET {url} node_id={node_id} depth={depth}")
        resp = requests.get(url, headers=headers, params=params, timeout=timeout)

        if resp.status_code == 403:
            return {"status": "error", "message": "Invalid FIGMA_API_KEY or no access to this file"}
        if resp.status_code == 404:
            return {"status": "error", "message": f"File '{file_key}' not found"}
        if resp.status_code != 200:
            return {"status": "error", "message": f"HTTP {resp.status_code}: {resp.text[:300]}"}

        raw: Dict = resp.json()

        # ── Extract document data ──────────────────────────────────────────
        if node_id:
            nodes = raw.get("nodes", {})
            document = list(nodes.values()) if nodes else []
        else:
            document = raw.get("document", {})

        # ── Extract global styles ──────────────────────────────────────────
        styles: Dict = {}
        raw_styles = raw.get("styles", {})
        for style_id, style_info in raw_styles.items():
            styles[style_id] = {
                "name": style_info.get("name", ""),
                "styleType": style_info.get("styleType", ""),
                "description": style_info.get("description", ""),
            }

        # ── Extract color swatches from fills ─────────────────────────────
        colors = _extract_colors(document if isinstance(document, dict) else {})

        return {
            "status": "ok",
            "file_key": file_key,
            "node_id": node_id,
            "name": raw.get("name", ""),
            "last_modified": raw.get("lastModified", ""),
            "document": document,
            "styles": styles,
            "colors": colors,
        }

    except requests.Timeout:
        return {"status": "error", "message": f"Figma API timed out after {timeout}s"}
    except requests.RequestException as e:
        return {"status": "error", "message": f"Request failed: {e}"}
    except Exception as e:
        _log(f"fatal: {e}")
        return {"status": "error", "message": str(e)}


def _extract_colors(node: Dict, seen: Optional[set] = None) -> list:
    """Recursively collect unique RGBA fills from the document tree."""
    if seen is None:
        seen = set()
    colors = []

    def _rgba_to_hex(r, g, b) -> str:
        return "#{:02X}{:02X}{:02X}".format(
            round(r * 255), round(g * 255), round(b * 255)
        )

    fills = node.get("fills", [])
    for fill in fills:
        color = fill.get("color")
        if color and fill.get("type") == "SOLID":
            hex_val = _rgba_to_hex(
                color.get("r", 0), color.get("g", 0), color.get("b", 0)
            )
            if hex_val not in seen:
                seen.add(hex_val)
                colors.append({
                    "hex": hex_val,
                    "opacity": round(color.get("a", 1.0), 2),
                })

    for child in node.get("children", []):
        colors.extend(_extract_colors(child, seen))

    return colors


# ── Register tool ─────────────────────────────────────────────────────────────

figma_tool = FunctionTool(get_figma_data)

# ── MCP server ────────────────────────────────────────────────────────────────

app = Server("adk-figma-mcp")


@app.list_tools()
async def list_tools() -> list[mcp_types.Tool]:
    return [adk_to_mcp_tool_type(figma_tool)]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[mcp_types.Content]:
    if name != figma_tool.name:
        err = {"error": f"unknown tool '{name}'"}
        return [mcp_types.TextContent(type="text", text=json.dumps(err))]
    try:
        result = await figma_tool.run_async(args=arguments, tool_context=None)
        return [mcp_types.TextContent(type="text", text=json.dumps(result, indent=2))]
    except Exception as e:
        _log(f"call_tool error: {e}")
        err = {"error": f"Execution failed: {e}"}
        return [mcp_types.TextContent(type="text", text=json.dumps(err))]


# ── stdio runner ──────────────────────────────────────────────────────────────

async def run_stdio():
    async with mcp.server.stdio.stdio_server() as (r, w):
        await app.run(
            r, w,
            InitializationOptions(
                server_name=app.name,
                server_version="0.1.0",
                capabilities=app.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    try:
        asyncio.run(run_stdio())
    except KeyboardInterrupt:
        pass
