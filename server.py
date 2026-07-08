#!/usr/bin/env python3
"""
MCP server exposing two GitHub tools:
  - push_files  : create/update files in a repo branch (one commit)
  - trigger_workflow : dispatch a GitHub Actions workflow

Auth: reads GITHUB_TOKEN from environment (never accepted as a tool argument).
No stdout before MCP handshake; logging to stderr only.
"""

import asyncio, base64, json, os, sys
from typing import Dict, Optional

import requests

from mcp import types as mcp_types
from mcp.server.lowlevel import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.server.stdio

from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.mcp_tool.conversion_utils import adk_to_mcp_tool_type

_GITHUB_API = "https://api.github.com"


def _log(msg: str) -> None:
    print(f"[github] {msg}", file=sys.stderr)


def _headers() -> Dict[str, str]:
    token = os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise ValueError("GITHUB_TOKEN environment variable is not set")
    return {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


# ── Tool 1: push_files ───────────────────────────────────────────────────────

def push_files(
    repo: str,
    branch: str,
    files_json: str,
    commit_message: str,
) -> Dict:
    """
    Create or update multiple files in a GitHub repository in a single logical commit.

    Args:
        repo: Full repository name, e.g. "owner/my-app".
        branch: Target branch, e.g. "main" or "deploy/figma".
        files_json: JSON array of objects with "path" and "content" keys.
                    Example: [{"path": "src/App.jsx", "content": "..."}]
        commit_message: Git commit message.

    Returns:
        JSON-safe dict with status and per-file results.
    """
    try:
        hdrs = _headers()
    except ValueError as e:
        return {"status": "error", "message": str(e)}

    try:
        files = json.loads(files_json) if isinstance(files_json, str) else files_json
        if not isinstance(files, list):
            return {"status": "error", "message": "files_json must be a JSON array"}
    except json.JSONDecodeError as e:
        return {"status": "error", "message": f"Invalid JSON in files_json: {e}"}

    results = []

    for entry in files:
        path: str = entry.get("path", "").strip()
        content: str = entry.get("content", "")

        if not path:
            results.append({"path": path, "status": "error", "detail": "empty path"})
            continue

        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        url = f"{_GITHUB_API}/repos/{repo}/contents/{path}"

        # Fetch existing SHA (needed to update, not just create)
        sha: Optional[str] = None
        try:
            get_resp = requests.get(url, headers=hdrs, params={"ref": branch}, timeout=10)
            if get_resp.status_code == 200:
                sha = get_resp.json().get("sha")
        except requests.RequestException as e:
            _log(f"GET {path} failed: {e}")

        payload: Dict = {
            "message": commit_message,
            "content": encoded,
            "branch": branch,
        }
        if sha:
            payload["sha"] = sha

        try:
            put_resp = requests.put(url, headers=hdrs, json=payload, timeout=15)
            if put_resp.status_code in (200, 201):
                results.append({"path": path, "status": "ok"})
            else:
                results.append({
                    "path": path,
                    "status": "error",
                    "detail": put_resp.json().get("message", put_resp.text[:200]),
                })
        except requests.RequestException as e:
            results.append({"path": path, "status": "error", "detail": str(e)})

    all_ok = all(r["status"] == "ok" for r in results)
    return {
        "status": "ok" if all_ok else "partial_failure",
        "repo": repo,
        "branch": branch,
        "files": results,
    }


# ── Tool 2: trigger_workflow ─────────────────────────────────────────────────

def trigger_workflow(
    repo: str,
    workflow_id: str,
    ref: str = "main",
    inputs_json: Optional[str] = None,
) -> Dict:
    """
    Trigger a GitHub Actions workflow_dispatch event.

    Args:
        repo: Full repository name, e.g. "owner/my-app".
        workflow_id: Workflow filename, e.g. "deploy.yml".
        ref: Branch or tag to run on (default "main").
        inputs_json: Optional JSON object of workflow inputs,
                     e.g. '{"environment": "production"}'.

    Returns:
        JSON-safe dict with status and message.
    """
    try:
        hdrs = _headers()
    except ValueError as e:
        return {"status": "error", "message": str(e)}

    payload: Dict = {"ref": ref}

    if inputs_json:
        try:
            parsed = json.loads(inputs_json) if isinstance(inputs_json, str) else inputs_json
            if isinstance(parsed, dict):
                payload["inputs"] = parsed
        except json.JSONDecodeError as e:
            _log(f"inputs_json parse warning: {e}")

    url = f"{_GITHUB_API}/repos/{repo}/actions/workflows/{workflow_id}/dispatches"

    try:
        resp = requests.post(url, headers=hdrs, json=payload, timeout=15)
    except requests.RequestException as e:
        return {"status": "error", "message": f"Request failed: {e}"}

    if resp.status_code == 204:
        return {
            "status": "ok",
            "message": f"Workflow '{workflow_id}' dispatched on {repo}@{ref}",
            "repo": repo,
            "workflow": workflow_id,
            "ref": ref,
        }

    try:
        detail = resp.json().get("message", resp.text[:300])
    except Exception:
        detail = resp.text[:300]

    return {"status": "error", "message": f"HTTP {resp.status_code}: {detail}"}


# ── Register tools ────────────────────────────────────────────────────────────

_tools = [FunctionTool(push_files), FunctionTool(trigger_workflow)]
_tool_map = {t.name: t for t in _tools}

# ── MCP server ────────────────────────────────────────────────────────────────

app = Server("adk-github-mcp")


@app.list_tools()
async def list_tools() -> list[mcp_types.Tool]:
    return [adk_to_mcp_tool_type(t) for t in _tools]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[mcp_types.Content]:
    tool = _tool_map.get(name)
    if tool is None:
        err = {"error": f"unknown tool '{name}'"}
        return [mcp_types.TextContent(type="text", text=json.dumps(err))]
    try:
        result = await tool.run_async(args=arguments, tool_context=None)
        return [mcp_types.TextContent(type="text", text=json.dumps(result, indent=2))]
    except Exception as e:
        _log(f"call_tool error ({name}): {e}")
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
