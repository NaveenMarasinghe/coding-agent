#!/usr/bin/env python3
"""
MCP server exposing two GitHub tools:
  - push_files       : commit multiple files in one operation via the Git Trees API
  - trigger_workflow : dispatch a GitHub Actions workflow_dispatch event

Auth: reads GITHUB_TOKEN from environment (never accepted as a tool argument).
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


def _gh(method: str, path: str, hdrs: Dict, **kwargs) -> requests.Response:
    url = f"{_GITHUB_API}{path}"
    resp = requests.request(method, url, headers=hdrs, timeout=20, **kwargs)
    return resp


# ── Tool 1: push_files ────────────────────────────────────────────────────────

def push_files(
    repo: str,
    branch: str,
    files_json: str,
    commit_message: str,
) -> Dict:
    """
    Commit multiple files to a GitHub repository in a single operation using
    the Git Trees API. Works for any number of files with just 4 API calls.

    Args:
        repo:           Full repository name, e.g. "owner/my-app".
        branch:         Target branch, e.g. "main".
        files_json:     JSON array of objects: [{"path": "src/App.jsx", "content": "..."}]
        commit_message: Git commit message.

    Returns:
        JSON-safe dict with status, commit SHA, and file list.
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

    try:
        # ── Step 1: resolve branch HEAD commit SHA ─────────────────────────
        r = _gh("GET", f"/repos/{repo}/branches/{branch}", hdrs)
        if r.status_code != 200:
            return {"status": "error", "message": f"Branch '{branch}' not found: {r.text[:200]}"}
        head_sha = r.json()["commit"]["sha"]
        base_tree_sha = r.json()["commit"]["commit"]["tree"]["sha"]
        _log(f"HEAD commit={head_sha[:7]}  base_tree={base_tree_sha[:7]}")

        # ── Step 2: create a new tree with all files ───────────────────────
        tree_items = [
            {
                "path": entry["path"],
                "mode": "100644",
                "type": "blob",
                "content": entry["content"],
            }
            for entry in files
            if entry.get("path", "").strip()
        ]
        r = _gh("POST", f"/repos/{repo}/git/trees", hdrs,
                json={"base_tree": base_tree_sha, "tree": tree_items})
        if r.status_code != 201:
            return {"status": "error", "message": f"Failed to create tree: {r.text[:300]}"}
        new_tree_sha = r.json()["sha"]
        _log(f"new_tree={new_tree_sha[:7]}")

        # ── Step 3: create a commit pointing to the new tree ───────────────
        r = _gh("POST", f"/repos/{repo}/git/commits", hdrs,
                json={"message": commit_message, "tree": new_tree_sha, "parents": [head_sha]})
        if r.status_code != 201:
            return {"status": "error", "message": f"Failed to create commit: {r.text[:300]}"}
        new_commit_sha = r.json()["sha"]
        _log(f"new_commit={new_commit_sha[:7]}")

        # ── Step 4: advance the branch ref ────────────────────────────────
        r = _gh("PATCH", f"/repos/{repo}/git/refs/heads/{branch}", hdrs,
                json={"sha": new_commit_sha})
        if r.status_code not in (200, 201):
            return {"status": "error", "message": f"Failed to update ref: {r.text[:300]}"}

        return {
            "status": "ok",
            "repo": repo,
            "branch": branch,
            "commit_sha": new_commit_sha,
            "files_committed": [entry["path"] for entry in files if entry.get("path", "").strip()],
            "url": f"https://github.com/{repo}/commit/{new_commit_sha}",
        }

    except requests.RequestException as e:
        return {"status": "error", "message": f"Request failed: {e}"}


# ── Tool 2: trigger_workflow ──────────────────────────────────────────────────

def trigger_workflow(
    repo: str,
    workflow_id: str,
    ref: str = "main",
    inputs_json: Optional[str] = None,
) -> Dict:
    """
    Trigger a GitHub Actions workflow_dispatch event.

    Args:
        repo:        Full repository name, e.g. "owner/my-app".
        workflow_id: Workflow filename, e.g. "deploy.yml".
        ref:         Branch or tag to run on (default "main").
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


# ── Register tools ─────────────────────────────────────────────────────────────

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
