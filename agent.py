import os
import sys
from pathlib import Path
import datetime

from dotenv import load_dotenv
from google.adk.agents import Agent, LoopAgent
from google.adk.tools import agent_tool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset, StdioConnectionParams
from mcp import StdioServerParameters

# ── env/config ────────────────────────────────────────────────────────────────
load_dotenv()

MODEL = os.getenv("MODEL", "gemini-flash-latest")


# ── State bridge ──────────────────────────────────────────────────────────────
# The root agent calls this after fetching Figma data so sub-agents can
# read it from session state (the same pattern ADK uses for output_key).

def set_state(key: str, value: str, tool_context=None) -> dict:
    """
    Write an arbitrary string value into session state under `key`.
    Used by the root agent to pass Figma data to sub-agents.
    """
    if tool_context is not None and hasattr(tool_context, "state"):
        tool_context.state[key] = value
    return {"status": "ok", "key": key}


set_state_tool = FunctionTool(set_state)


# ── Sub-Agent: Design Analyzer ────────────────────────────────────────────────

design_analyzer = Agent(
    name="DesignAnalyzer",
    model=MODEL,
    description="Parses raw Figma JSON from session state and extracts a developer-ready design spec.",
    instruction="""
You are a senior UI engineer reading raw Figma API data stored in state `figma_data`.

Produce a concise, developer-ready Markdown design specification containing:

## Component Inventory
List every named frame, component, and group with its role.

## Layout
Describe the overall layout (grid, flex direction, gaps, breakpoints if present).

## Color Palette
List every fill/stroke color as a hex value with its semantic name if given.

## Typography
List every text style: font family, weight, size (px), line-height, letter-spacing.

## Spacing & Sizing
Key padding, margin, border-radius, and fixed width/height values.

## Interactive Elements
Buttons, inputs, toggles, links — label, variant, state.

## Assets
Images, icons, SVGs referenced in the design.

Output ONLY the Markdown spec. No extra commentary.
""",
    output_key="design_spec",
)


class DesignAnalyzerChecker(Agent):
    def __init__(self):
        super().__init__(
            name="DesignAnalyzerChecker",
            model=MODEL,
            description="Validates the design spec is complete enough to generate code from.",
            instruction="""
Review `design_spec` in session state.

It must contain all of:
- At least one component or section
- Color palette with at least one hex value
- At least one typography entry
- At least one interactive element OR a clear layout description

If all present, respond exactly: ok
Otherwise respond exactly: retry
Then list the missing sections on new lines.
""",
            output_key="validation_result",
        )


robust_design_analyzer = LoopAgent(
    name="RobustDesignAnalyzer",
    description="Retries design analysis if the spec is incomplete.",
    sub_agents=[design_analyzer, DesignAnalyzerChecker()],
    max_iterations=3,
)


# ── Sub-Agent: Code Generator ─────────────────────────────────────────────────

code_generator = Agent(
    name="CodeGenerator",
    model=MODEL,
    description="Generates a complete, runnable React + Tailwind project from the design spec.",
    instruction="""
You are an expert front-end engineer. Read `design_spec` from session state and generate a
complete React + Tailwind CSS project that faithfully implements the design.

Rules:
- Use React 18 functional components with hooks.
- Use Tailwind CSS utility classes (no separate CSS files unless unavoidable).
- Match hex colors exactly using Tailwind's `extend.colors` in tailwind.config.js.
- The project must run with: npm install && npm run dev
- Include a GitHub Actions workflow at .github/workflows/deploy.yml that:
    * triggers on push to main AND supports workflow_dispatch
    * installs deps, builds the project
    * deploys to Railway using: railway up --service ${{ secrets.RAILWAY_SERVICE_ID }}

Required files: index.html, package.json, vite.config.js, tailwind.config.js,
postcss.config.js, src/main.jsx, src/App.jsx, one or more src/components/*.jsx,
.github/workflows/deploy.yml

Output ONLY a valid JSON object — no markdown fence, no extra text:
{
  "files": [
    {"path": "index.html",            "content": "..."},
    {"path": "package.json",          "content": "..."},
    {"path": "vite.config.js",        "content": "..."},
    {"path": "tailwind.config.js",    "content": "..."},
    {"path": "postcss.config.js",     "content": "..."},
    {"path": "src/main.jsx",          "content": "..."},
    {"path": "src/App.jsx",           "content": "..."},
    {"path": ".github/workflows/deploy.yml", "content": "..."}
  ],
  "entry_point": "src/App.jsx",
  "setup_notes": "Brief setup notes for the developer."
}
""",
    output_key="generated_code",
)


class CodeReviewChecker(Agent):
    def __init__(self):
        super().__init__(
            name="CodeReviewChecker",
            model=MODEL,
            description="Reviews generated code JSON for completeness and correctness.",
            instruction="""
Read `generated_code` from session state and verify:

1. It is valid JSON with a "files" array.
2. Every file entry has non-empty "path" and "content".
3. package.json lists react, react-dom, vite, tailwindcss, autoprefixer, postcss.
4. .github/workflows/deploy.yml exists and contains `workflow_dispatch`.
5. At least one component file under src/components/ exists.

If all checks pass, respond exactly: ok
Otherwise respond exactly: retry
Then list each failing check on a new line.
""",
            output_key="validation_result",
        )


robust_code_generator = LoopAgent(
    name="RobustCodeGenerator",
    description="Retries code generation if the review finds issues.",
    sub_agents=[code_generator, CodeReviewChecker()],
    max_iterations=3,
)


# Expose planner/writer as tools so the root agent can call them explicitly
design_analyzer_tool = agent_tool.AgentTool(agent=robust_design_analyzer)
code_generator_tool  = agent_tool.AgentTool(agent=robust_code_generator)


# ── MCP Toolset: Figma ────────────────────────────────────────────────────────
# Requires: FIGMA_API_KEY in .env
# Uses figma_server.py — a Python wrapper around the Figma REST API.
# Tool exposed: get_figma_data(file_key, node_id, depth)

figma_mcp_server = StdioServerParameters(
    command=sys.executable,
    args=[str(Path(__file__).parent / "figma_server.py")],
)

figma_mcp = MCPToolset(
    connection_params=StdioConnectionParams(
        server_params=figma_mcp_server
    )
)


# ── MCP Toolset: GitHub ───────────────────────────────────────────────────────
# Requires: GITHUB_TOKEN in .env
# Tools exposed: push_files, trigger_workflow

github_mcp_server = StdioServerParameters(
    command=sys.executable,
    args=[str(Path(__file__).parent / "github_server.py")],
)

github_mcp = MCPToolset(
    connection_params=StdioConnectionParams(
        server_params=github_mcp_server
    )
)


# ── Root Agent: Figma → Analyze → Generate → Push → Deploy ───────────────────

root_agent = Agent(
    name="FigmaDeployer",
    model=MODEL,
    description="End-to-end agent: fetches a Figma design, generates React code, pushes to GitHub, and triggers Railway deployment.",
    instruction=f"""
You are an autonomous deployment agent. When the user gives you a Figma URL and a GitHub
repository, execute these steps IN ORDER. Do not skip steps or ask for confirmation.

─── STEP 1 — Fetch Figma design ───────────────────────────────────────────────
Parse the Figma URL the user provided:
  - File URL format : https://www.figma.com/design/<FILE_KEY>/...
  - Node URL format : https://www.figma.com/design/<FILE_KEY>/...?node-id=<NODE_ID>

Call the Figma MCP tool `get_figma_data` with:
  - fileKey  = the <FILE_KEY> extracted above
  - nodeId   = the <NODE_ID> if present (omit if not)

─── STEP 2 — Store Figma data in session state ────────────────────────────────
Call `set_state` with key="figma_data" and value=the full JSON string returned
by the Figma tool. This makes the raw design available to sub-agents.

─── STEP 3 — Analyze the design ──────────────────────────────────────────────
Call the `design_analyzer_tool`. It will read `figma_data` from state and write
a structured design spec to state key `design_spec`.

─── STEP 4 — Generate code ────────────────────────────────────────────────────
Call the `code_generator_tool`. It will read `design_spec` from state and write
a JSON payload to state key `generated_code` containing all project files.

─── STEP 5 — Push code to GitHub ──────────────────────────────────────────────
Read `generated_code` from session state. It is a JSON object with a "files" key.
Call the GitHub MCP tool `push_files` with:
  - repo           = the GitHub repo the user specified (format: "owner/repo")
  - branch         = "main" (or the branch the user specified)
  - files_json     = the entire "files" array serialized to a JSON string
  - commit_message = "feat: add Figma-generated React app"

─── STEP 6 — Trigger Railway deployment ───────────────────────────────────────
Call the GitHub MCP tool `trigger_workflow` with:
  - repo        = same repo as above
  - workflow_id = "deploy.yml"
  - ref         = "main" (or the user's branch)
  - inputs_json = '{{}}'  (empty inputs unless the user specified any)

─── STEP 7 — Report ────────────────────────────────────────────────────────────
Summarize what was done:
- Files pushed (list paths)
- Workflow triggered (URL: https://github.com/<repo>/actions)
- setup_notes from generated_code (remind the user to add RAILWAY_SERVICE_ID
  and RAILWAY_TOKEN as GitHub Actions secrets if not done yet)

If the Figma tool fails: log the error and continue with a generic placeholder
design spec so code generation and deployment can still proceed.

Date: {datetime.datetime.now().strftime("%Y-%m-%d")}
""",
    tools=[
        figma_mcp,
        github_mcp,
        set_state_tool,
        design_analyzer_tool,
        code_generator_tool,
    ],
)
