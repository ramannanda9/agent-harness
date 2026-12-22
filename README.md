# react-agent-harness

Bring-your-own-LLM multi-agent harness: hybrid DAG planning with replan-on-failure,
two-tier memory (semantic KV + episodic vector), a streaming-primary event model,
and cost/token budgets with per-call-site attribution (classifier, router,
planner, synthesizer, agent).

Config-driven — register tools and agents, run any goal. No subclassing.

## Install

```bash
pip install react-agent-harness                      # the core package
pip install "react-agent-harness[tui,anthropic]"     # agent-harness chat, with an Anthropic API key
```

From a checkout, for development and the examples:

```bash
pip install -e ".[dev]"                              # core + tests + lint
pip install -e ".[openai,http,dev]"                  # OpenAI adapter + HTTPFetch tool
pip install -e ".[lance,redis,dev]"                  # LanceDB + Redis durable memory
pip install -e ".[mcp]"                              # MCP tool adapter
pip install -e ".[otel]"                             # OpenTelemetry tracing
pip install -e ".[acp]"                              # serve agents to editors (ACP)
pip install -e ".[tui]"                              # terminal client for ACP agents
```

The core package has no runtime dependencies. The `openai`, `http`, `lance`,
`redis`, `anthropic`, `mcp`, `otel`, `acp`, and `tui` extras pull in heavier
libs only if you opt in.

## Quickstart

```bash
python examples/quickstart.py                          # mock LLM, no keys, no network
OPENAI_API_KEY=sk-... python examples/openai_demo.py   # real OpenAI + HTTPFetch
```

`quickstart.py` exercises the full wiring against a deterministic `MockLLM`.
`openai_demo.py` runs the same shape against a real model — streams live
events to stdout and prints elapsed time + cost at the end.

## Architecture

```
harness/runtime.py          AgentRuntime — single entry point; BudgetGuard with cost/token caps + per-call-site breakdown
harness/events.py           BusEvent + EventType — canonical event vocabulary
harness/llm/openai.py       OpenAILLM — OpenAI API-key adapter with usage + cost tracking
harness/llm/anthropic.py    AnthropicLLM — direct Anthropic API-key adapter with prompt-caching support
harness/llm/claude_code.py  ClaudeCodeLLM — Claude subscription OAuth adapter (experimental, ToS caveats)
harness/llm/openai_codex.py OpenAICodexLLM — ChatGPT subscription OAuth adapter (experimental, ToS caveats)
harness/llm/auth.py         Shared OAuth + auth-file primitives for the subscription adapters
harness/llm/fallback.py     FallbackLLM — transparent retry on transient upstream errors
harness/llm/routing.py      RoutingLLM — dispatch calls to different adapters by a selector
harness/trace.py            JSONL trace recorder + replay — durable, per-event flush
harness/trace_viewer.py     Local web timeline viewer for recorded JSONL traces
harness/annotation.py       Annotation store + AnnotationHook — RLHF trajectory capture
harness/hitl.py             HITL approval gate — interactive CLI, session-allow list
harness/tool_policy.py      Persistent tool policy — user-scoped allow rules, CLI management
harness/console.py          ConsoleRenderer — centralised BusEvent formatting + render_budget helper
harness/steering.py         Async steering — agent.steer(text), StdinRouter pub/sub, FileSteer, factory helpers
harness/checkpoint.py       CheckpointStore + _ResumeHint + maybe_resume_key — pluggable run-state persistence (file + Redis): step logs, atomic snapshots, leases; auto-resume built into dispatch_stream / run_stream
harness/runlog.py           RunLog — a run as an append-only log of states: delta memory, fold, history, fork
harness/runstate.py         RunState / OrchestratorState — the explicit, serializable position of a run: step + phase, per-action and per-task status, budget, failure reason
harness/otel.py             OTELHook — OpenTelemetry span exporter (opt-in)
harness/executor_bridge.py  ExecutorBridge + ExecutorTool + SandboxPolicy — controlled subprocess launcher; OS sandbox (Seatbelt, Landlock) or Docker
harness/command_rules.py    CommandRules — allow / ask / deny a command from its words; shell lines split per command
harness/exec_policy.py      load_exec_policy — executor tools, sandbox and command rules from a TOML file
harness/oauth_browser.py    Localhost OAuth callback server + open_or_print_url — shared by MCP browser-OAuth and LLM login flows
harness/persistent.py       PersistentAgent + SQLiteSessionStore — durable chat sessions around user-built agents
harness/postgres.py         Postgres checkpoint + session stores — shared, kept state for runs and sessions
harness/parking.py          Parked runs — pause, deferred approvals, waits; resumed by answer / signal / wake_due
orchestrator/planner.py     Hybrid DAG orchestrator — plan, replan, synthesize
agents/base.py              Generic BaseAgent — ReAct loop, no subclassing needed
memory/manager.py           MemoryManager — semantic KV + episodic vector
memory/working.py           WorkingMemory — LLM summarization eviction, checkpoint/restore
memory/episodic_lance.py    LanceDB episodic store — IVF_PQ ANN, batch writes
memory/redis_store.py       Redis semantic store — durable KV with TTL
memory/stores.py            InMemory stores — local dev default, no deps
tools/builtin/http_fetch.py HTTPFetch — minimal read-only GET tool
tools/builtin/fetch_image.py FetchImage — fetch URL and return OpenAI image_url block
tools/builtin/subagent.py   SubAgentTool — expose a BaseAgent as a parent-callable streaming tool
tools/mcp/adapter.py        MCP tool adapter — stdio, SSE, streamable-HTTP transports
tools/mcp/auth.py           ApiKeyMCPAuth + BrowserOAuthMCPAuth — auth primitives for remote MCP servers
harness/streaming.py        Multi-producer fan-in for parallel streaming tools (sub-agents)
```

Execution is **streaming-primary**: every path yields `BusEvent`s for
dispatch, routing, plan, thoughts, tool calls, observations, task completions,
replans, and synthesis. The blocking variants drain the same stream.

`dispatch_stream(goal)` is the recommended entry point — it classifies
complexity with one cheap LLM call and delegates automatically to the routed
or orchestrated path. Use the lower-level paths directly only when you need
explicit control.

## Examples

| Script | What it shows | Requires |
|---|---|---|
| `examples/quickstart.py` | End-to-end against `MockLLM` + `EchoTool` — reference wiring. | nothing |
| `examples/openai_demo.py` | Real OpenAI + `HTTPFetch` + `shell` (via `ah-executor`), routed single-agent run, live event stream, cost reporting. | `OPENAI_API_KEY`, `[openai,http]` |
| `examples/vision_demo.py` | Multimodal agent: fetches two images in parallel via `FetchImage`, describes each using the LLM's vision capability, synthesises a report. | `OPENAI_API_KEY`, `[openai,http]` |
| `examples/complex_sysaudit_demo.py` | Three heterogeneous agents in parallel: `shell_agent` (ah-executor), `filesystem_agent` (MCP), `web_agent` (HTTPFetch) — orchestrated path, DAG plan, synthesis. | `OPENAI_API_KEY`, `[openai,http,mcp]`, `ah-executor`, `npx` |
| `examples/executor_bridge_demo.py` | `ExecutorBridge` backends side-by-side: allowlist, env scrubbing, Docker network/fs isolation, timeout, positional-arg tools. | `ah-executor` and/or Docker |
| `examples/durable_memory_demo.py` | Redis (semantic) + LanceDB (episodic) memory persistence across two related goals. | `OPENAI_API_KEY`, `[openai,redis,lance]`, Redis reachable |
| `examples/mcp_demo.py` | Connects to an MCP filesystem server and gives the agent its tools. | `OPENAI_API_KEY`, `[openai,mcp]`, `npx` |
| `examples/mcp_auth_demo.py` | Connects to an authenticated remote MCP server using bearer or auth-file credentials. | `OPENAI_API_KEY`, `[openai,mcp]`, `MCP_URL`, `MCP_BEARER_TOKEN` or `MCP_AUTH_PROVIDER` |
| `examples/subscription_auth_demo.py` | Runs an agent through subscription-backed providers: direct `openai-codex` OAuth or direct `claude-code` OAuth. | `agent-harness login openai-codex` or `agent-harness login claude-code` |
| `examples/coordinator_demo.py` | Sub-agent-as-tool pattern: a `coordinator` ReAct agent delegates dynamically to `researcher` / `analyst` / `reporter` via `SubAgentTool`. Demonstrates parallel delegation through `actions: [...]`. | `OPENAI_API_KEY`, `[openai,http]` |
| `examples/persistent_agent_demo.py` | Persistent local assistant: SQLite session + semantic memory, Lance episodic memory, shell tool, and a browser researcher via `@playwright/mcp`. Supports `--provider openai`, `--provider openai-codex`, or `--provider claude-code`. | `[openai,mcp,lance]`, `OPENAI_API_KEY` or `python -m harness.cli login openai-codex` / `claude-code`, `ah-executor`, `npx` (Node 18+) |

## Adding a new domain (3 steps)

```python
# 1. Register tools
tools.register(MyTool())

# 2. Register agent config — no subclassing
agents.register(AgentConfig(
    agent_id="my_agent",
    role="does X using tools Y and Z",
    system_prompt="You are an expert at X...",
    allowed_tools=["my_tool"],
))

# 3. Run
result = await runtime.dispatch("my goal")
```

Agents can also attach reusable prompt skills from Agent Skills-style
directories:

```text
skills/
  web-research/
    SKILL.md
    references/   # optional
    scripts/      # optional
```

```md
---
name: web-research
description: Research current information from primary sources.
allowed-tools:
  - browser_navigate
  - browser_snapshot
---

Prefer primary sources, capture dates, and cite URLs.
```

```python
from harness.skills import load_skill, load_skills

web_research = load_skill("skills/web-research")
# Or load every immediate child directory with a SKILL.md:
# skills = load_skills("skills")
# Calling load_skills() with no path loads ~/.agent-harness/skills
# and returns [] when that default directory does not exist.

agents.register(AgentConfig(
    agent_id="researcher",
    role="researches current information",
    system_prompt="You are a careful research agent.",
    allowed_tools=["browser_navigate", "browser_snapshot"],
    skills=[web_research],
))
```

Skills add reusable instructions and tool hints to that agent's system prompt.
They do not grant tools; `allowed-tools` in `SKILL.md` is treated as a hint
only. Tool access still comes from the wired tool map and the agent's
configured tool surface. You can also construct `Skill(...)` directly when a
programmatic skill is more convenient.

## LLM clients

The harness is **BYO-LLM.** Any object with
`async def complete(system, messages, **kwargs) -> dict` works. Optional
`async def stream_complete(system, messages) -> AsyncGenerator[str, None]`
enables `TOKEN` events.

The OpenAI adapter is shipped because it's the easiest spin:

```python
from harness.llm.openai import OpenAILLM

llm = OpenAILLM(model="gpt-4o-mini")                # reads OPENAI_API_KEY from env
runtime = AgentRuntime(..., llm=llm)
```

Reasoning effort can be set once on an adapter, or overridden for one agent:

```python
llm = OpenAILLM(model="gpt-5", reasoning_effort="high")

researcher = AgentConfig(
    agent_id="researcher",
    role="deep research",
    system_prompt="Research carefully.",
    allowed_tools=["web_search"],
    reasoning_effort="medium",  # overrides the adapter default for this agent
)
```

The adapter includes the configured value on every provider request. OpenAI
supports `none`, `minimal`, `low`, `medium`, `high`, and `xhigh`; Anthropic
supports `low`, `medium`, `high`, `xhigh`, and `max` on compatible models.
Unsupported provider/value combinations fail before the request is sent.

### Server tools (web search) and their events

`AnthropicLLM` and `ClaudeCodeLLM` forward `tools` to the Messages API, so
Anthropic's server tools (such as web search) run inside the call. Pass
`on_event` to see what they do while the text streams. Text still arrives as
the string deltas; `on_event` receives normalized dicts alongside it
(`harness.llm.server_tools`):

```python
seen = []
async for delta in llm.stream_complete(
    system, messages,
    tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}],
    on_event=seen.append,
):
    ...
# seen: {"type": "tool_use", "name": "web_search", "input": {"query": ...}}  before the search runs
#       {"type": "tool_result", "name": "web_search", "results": [{"url", "title", "page_age"}]}
#       {"type": "citation", "url": ..., "title": ..., "cited_text": ...}  sources the text cites
#       {"type": "stop", "reason": "end_turn" | "pause_turn" | ...}
```

Show citations to your users when you display search-backed answers. Clients
that support this set `SERVER_TOOL_EVENTS = True`, so callers can feature-detect
it. Without `on_event`, both clients behave exactly as before.

Credential-backed adapters can also plug into the same contract. This is the
shape used for provider-specific subscription or OAuth flows without teaching
agents about auth:

```bash
agent-harness login openai-codex
agent-harness auth status openai-codex
agent-harness login claude-code
agent-harness auth status claude-code
```

> **⚠️ Subscription adapters are experimental — use the metered API in production.**
>
> `OpenAICodexLLM` and `ClaudeCodeLLM` bridge **ChatGPT / Claude
> subscription OAuth credentials** into the harness by talking to
> internal CLI endpoints with CLI-shaped User-Agent and billing headers.
> This route:
>
> - **May violate OpenAI's and Anthropic's Terms of Service.** Both
>   providers prohibit using subscription accounts (ChatGPT Plus/Pro,
>   Claude Pro/Max) for arbitrary programmatic access — subscriptions
>   price for the official CLI's intended use only.
> - **May result in account suspension** if abuse detection classifies
>   harness traffic as misuse.
> - **Depends on undocumented internal endpoints**
>   (`/backend-api/codex/responses`, the Anthropic Messages API with
>   `claude-code-*` beta flags) that providers can change or revoke at
>   any time.
>
> **Use these adapters only for personal research on accounts you own.**
> Do not use them to serve other users. For anything else, prefer the
> metered API path:
>
> - `OpenAILLM` with `OPENAI_API_KEY` (optionally routed through a
>   gateway like LiteLLM/Helicone for cost headers).
> - The standard Anthropic Messages API with an Anthropic API key.

Direct `openai-codex` OAuth follows the Codex/Pi-style ChatGPT
subscription route rather than the stable OpenAI Platform API. The
Codex OAuth client id can be overridden with
`AGENT_HARNESS_OPENAI_CODEX_CLIENT_ID`.

```python
from harness.llm.openai_codex import OpenAICodexLLM

llm = OpenAICodexLLM(
    model="gpt-6.1-sol",
    auth_file="~/.agent-harness/auth/auth.json",  # Pi-shaped openai-codex OAuth entry
)
runtime = AgentRuntime(..., llm=llm)
```

`OpenAICodexLLM` calls the Codex backend directly
(`https://chatgpt.com/backend-api/codex/responses`) with OAuth credentials.
The stable fallback remains `OpenAILLM` with `OPENAI_API_KEY`.

For Claude Code-style setups, use `ClaudeCodeLLM` with Claude Pro/Max OAuth
credentials stored in the same auth file. It calls the Anthropic Messages API
directly with Claude-Code-compatible OAuth headers:

```bash
agent-harness login claude-code
python examples/subscription_auth_demo.py claude-code
```

```python
from harness.llm.claude_code import ClaudeCodeLLM

llm = ClaudeCodeLLM(
    model="claude-sonnet-5-6",
    auth_file="~/.agent-harness/auth/auth.json",
)
```

### Cost shaping + reliability

Two patterns, ordered by how production teams actually solve this:

**1. Per-call-site LLM injection (the recommended pattern)**

`AgentRuntime` exposes one slot per orchestrator call site. Each defaults to
`llm` when unset, so existing code keeps working. The classifier and router
both see only the goal + agent descriptions (~300 tokens) and emit a
one-token decision — natural candidates for a cheaper model. The planner
and synthesiser produce structured DAGs and final answers and usually want
to stay on the main model.

```python
runtime = AgentRuntime(
    agent_registry=agents,
    tool_registry=tools,
    memory=memory,
    llm=premium,                 # default — agent ReAct loops use this
    classifier_llm=cheap,        # simple vs complex dispatch decision
    router_llm=cheap,            # single-agent picker
    # planner_llm=...            # defaults to llm; override only if you want
    # synthesizer_llm=...        # defaults to llm
)
```

No guessing, no keyword matching, no fragility — you read the runtime
construction and you know exactly which model serves which purpose. The
budget guard is wired into every distinct LLM instance automatically
(deduped by object identity, so injecting the same wrapper into multiple
slots costs no extra calls).

**2. `FallbackLLM` for resilience**

Try each adapter in order; transparently switch to the next on rate
limits, timeouts, or 5xx errors:

```python
from harness.llm.fallback import FallbackLLM

llm = FallbackLLM([
    AnthropicLLM(model="claude-sonnet-5-6"),   # primary
    OpenAILLM(model="gpt-4o-mini"),            # backup
])
runtime = AgentRuntime(..., llm=llm)
print(llm.last_route)   # 0 if primary worked, 1 if backup did
```

Permanent errors (auth, bad request) propagate immediately — only transient
upstream errors trigger fallback. Customise with `transient_errors=...`.
Streaming retries only fire before the first token; mid-stream failures
propagate to preserve response integrity.

**3. `RoutingLLM` for bring-your-own-selector cases**

When you need runtime routing — capability gating (`vision` vs
`long_context`), learned classifiers (RouteLLM-style), cascade
routing (cheap-then-escalate-on-low-confidence) — wrap a routes dict
with your own selector callable:

```python
from harness.llm.routing import RoutingLLM

def by_capability(system, messages):
    if _needs_vision(messages):
        return "vision"
    if _estimated_tokens(system, messages) > 100_000:
        return "long_context"
    return "default"

llm = RoutingLLM(
    routes={
        "default":      OpenAILLM(model="gpt-4o-mini"),
        "vision":       OpenAILLM(model="gpt-4o"),
        "long_context": AnthropicLLM(model="claude-sonnet-5-6"),
    },
    selector=by_capability,
    default_route="default",
)
```

The harness intentionally does not ship default selectors. Naive selectors
(keyword matching, fixed token thresholds) misroute in subtle ways and
encourage the wrong mental model — if you're reaching for one, you almost
certainly want per-call-site injection instead.

Compose freely: `FallbackLLM([premium, backup])` injected into the
`llm=` slot gives the agent loops resilience, with `classifier_llm=cheap`
and `router_llm=cheap` shaping the cheap-call cost — all without a custom
selector.

---

`ClaudeCodeLLM` reads a `claude-code` OAuth entry, refreshes it automatically
when expired, and retries once after `401`/`403`. This mirrors Pi's Claude
Pro/Max extension approach rather than shelling out to the Claude CLI. The
default model is `claude-sonnet-5-6`;
set `CLAUDE_CODE_MODEL` or pass `model="claude-opus-5-6"` to choose another
model.

Both adapters stream incrementally — `stream_complete()` yields each
SSE delta token as it arrives, and `complete()` consumes the same
stream and returns the concatenated text once finished. Cost / token
usage is captured from the final stream event into `last_usage`.

The Claude billing header's `cc_version` is read from
`CLAUDE_CODE_VERSION` (env) or from `claude --version` if the CLI is
installed; falls back to `unknown` otherwise. Pinning a specific
version with `CLAUDE_CODE_VERSION=2.1.150` is recommended if you want
stable behavior across CLI upgrades.

Do not copy browser/app refresh tokens into repo files. Store OAuth auth files
under `~/.agent-harness/auth` or reuse an existing Pi auth file with private
file permissions (`0600`).

To use Anthropic / Gemini / Ollama / a local SGLang or vLLM server / anything
else — write a 30-line adapter implementing those two methods. See
`harness/llm/openai.py` for the reference shape; the harness never imports a
provider SDK directly.

## Built-in tools

One tool ships out of the box — `HTTPFetch`, intentionally boring. Anything
heavier (auth, retries, connection pooling, scraping) belongs in a tool you
write yourself. Tools just need `.name` and `async def execute(**kwargs)`.

```python
from tools.builtin.http_fetch import HTTPFetch

tools.register(HTTPFetch(max_bytes=64 * 1024))      # body capped at 64 KiB
```

Returns `{status, content_type, body, truncated, url}`. Errors come back as
`{"error": "..."}` so the agent treats them as observations rather than
crashing the loop.

## Memory write timing

- **During run**: `write_working_fact()` — lightweight KV, namespaced, short TTL
- **End of run**: `write_run_end()` — LLM extraction → global semantic + episodic vector

### Memory reconciliation (default-on)

`write_run_end` runs the LLM-arbitrated reconciler by default: instead of
extract-and-overwrite, the LLM sees existing relevant memory + new evidence
and emits a plan of per-fact actions (`ADD` / `UPDATE` / `MERGE` / `DELETE`
/ `NOOP`). Same call count as the legacy extraction step; the prompt is
larger only when there's existing context to reconcile against.

```python
manager = MemoryManager(
    semantic_store=…,
    episodic_store=…,
    llm=…,
    reconcile_on_write=True,           # default — set False for legacy extract path
    allow_destructive_reconcile=False, # default — DELETE actions demoted to NOOP
    auto_compact_threshold={"agent_task": 20},  # optional — fire compact()
                                                # when an agent accumulates this
                                                # many task episodes
)
```

`allow_destructive_reconcile=False` keeps the LLM from removing data unless
you've vetted that DELETE actions are sensible for your workload — demoted
decisions land in `manager.get_conflict_log()` so you can audit.

`manager.compact(goal="…", agent_id="…")` is the same primitive with no
new evidence — a pure cleanup pass that consolidates accumulated episodes
and prunes redundant facts. Triggered automatically by
`auto_compact_threshold`, or call it explicitly.

Episodic supersede is now **hard-delete** (no `active=False` tombstones
accumulating per run): `memory_policy="latest"` writes and reconciler
`DELETE` actions both remove rows.

If the LLM returns a response that doesn't parse as a reconcile plan
(older / smaller models that don't follow the multi-action schema),
`write_run_end` silently falls back to the legacy extract-and-overwrite
path — no crash, no missed run-end write.

### Tool-result caching (opt-in, per run)

`AgentConfig.cache_tool_results = True` memoizes tool calls within a single
run, keyed by `(tool_name, args)`. Useful for multi-agent runs where agents
redo each other's idempotent reads (`HTTPFetch` on stable URLs,
`kubectl get ...` discovery, MCP filesystem reads).

A tool can veto caching for itself with `cacheable = False` on the
instance — required for anything with side effects or time-dependent
output. Errors are never cached (a transient failure shouldn't poison the
rest of the run).

```python
class HTTPFetch:
    name = "http_fetch"
    cacheable = True  # default; explicit for clarity

agents.register(AgentConfig(
    agent_id="web",
    ...,
    cache_tool_results=True,
))
```

### Tool observation budget

Tool results emitted on the event stream stay intact, but the observation
text appended back into the agent's working memory is capped by
`AgentConfig.max_observation_chars` (default `20_000`). This prevents a
single browser snapshot, MCP response, or shell output from dominating the
next LLM call. When capped, the model sees a structured JSON envelope with
`truncated`, `original_chars`, `shown_chars`, `omitted_chars`, and `content`.

Set `max_observation_chars=0` to disable this cap for agents that must feed
full raw tool output back into the next step.

Defaults are in-memory (`InMemorySemanticStore`, `InMemoryEpisodicStore`).
For durable storage:

```python
# Semantic: Redis
import redis.asyncio as redis
from memory.redis_store import RedisSemanticStore

client = redis.Redis(host="localhost", decode_responses=True)
semantic = RedisSemanticStore(client, key_prefix="agent-harness:")

# Episodic: LanceDB
from memory.embedders import LocalEmbedder
from memory.episodic_lance import LanceDBEpisodicStore
episodic = LanceDBEpisodicStore(uri="./lance_episodic", embedder=LocalEmbedder())

memory = MemoryManager(semantic_store=semantic, episodic_store=episodic, llm=llm)
```

Or write your own backend conforming to the `SemanticStore` / `EpisodicStore`
protocols in `memory/manager.py`.

## Execution paths

### Recommended: `dispatch` / `dispatch_stream`

One call. The harness classifies the goal, picks the right path, and runs it.

```python
from harness.events import EventType

async for event in runtime.dispatch_stream("investigate the GPU spike on worker-07"):
    if event.type == EventType.DISPATCH:
        print(f"complexity={event.payload['complexity']} path={event.payload['path']}")
    elif event.type == EventType.ROUTE:
        print(f"→ {event.payload['agent_id']}: {event.payload['rationale']}")
    elif event.type == EventType.ACTION:
        print(f"  tool: {event.payload['tool']}")
    elif event.type == EventType.DONE:
        print(event.payload["answer"])
    elif event.type == EventType.TASK_DONE:
        print(event.payload["answer"])   # routed path ends here, no DONE

result = await runtime.dispatch("what is the capital of France?")  # blocking
```

**Classification logic:**
- 1 agent registered → always `"simple"`, no LLM call made.
- Multiple agents → one cheap LLM call classifies `"simple"` (one agent handles
  it end-to-end) or `"complex"` (benefits from task decomposition and specialist
  routing). Unknown response defaults to `"simple"`.
- `"simple"` path: LLM router picks the best agent → `run_routed_stream`.
- `"complex"` path: planner decomposes into a DAG → `run_stream`.

---

Four lower-level paths are available when you need explicit control:

### 1. Routed — `run_routed` / `run_routed_stream`

One lightweight LLM call picks the best agent, then that agent runs its
ReAct loop directly. No task decomposition, no synthesis step. Use this
for single-turn goals where one agent handles everything end-to-end.

```python
from harness.events import EventType

async for event in runtime.run_routed_stream("what is the current disk usage?"):
    if event.type == EventType.ROUTE:
        print(f"→ {event.payload['agent_id']}: {event.payload['rationale']}")
    elif event.type == EventType.ACTION:
        print(f"  tool: {event.payload['tool']}")
    elif event.type == EventType.TASK_DONE:
        print(event.payload["answer"])
```

Fast-path: if only one agent is registered, `route()` returns it immediately
without an LLM call.

### 2. Direct — `run_agent` / `run_agent_stream`

You name the agent; it runs its ReAct loop directly. Use when you already
know which agent to call and want to skip routing entirely.

```python
result = await runtime.run_agent("researcher", "summarise this document")
```

### 3. Orchestrated — `run` / `run_stream`

The planner decomposes the goal into a task DAG, assigns tasks to specialist
agents, runs them (in parallel where dependencies allow), and synthesises a
final answer. Use for multi-agent goals where different specialists handle
different parts of the work.

```python
async for event in runtime.run_stream("investigate GPU spike on worker-07"):
    if event.type == EventType.PLAN:
        for t in event.payload["plan"]["tasks"]:
            print(f"  {t['id']}@{t['agent_id']}: {t['instruction']}")
    elif event.type == EventType.REPLAN:
        print(f"[replan #{event.payload['replan_count']}]")
    elif event.type == EventType.DONE:
        print(event.payload["answer"])
```

### 4. Pre-built — `run_with_plan` / `run_with_plan_stream`

Supply a hand-written `Plan` and bypass the LLM planner entirely. Use
this for deterministic, repeatable workflows where the decomposition is
known upfront — CI pipelines, ETL jobs, scheduled tasks. The plan is
validated against registered agents before execution; everything
downstream (parallel batches, replan-on-failure, synthesis, memory
writes, steering) is identical to `run_stream`.

```python
from orchestrator.planner import Plan, Task

plan = Plan([
    Task("t1", "analyst",  "Analyse error logs from the last hour"),
    Task("t2", "reporter", "Write an incident summary", depends_on=["t1"]),
])

# streaming
async for event in runtime.run_with_plan_stream(plan, goal="Incident report"):
    if event.type == EventType.DONE:
        print(event.payload["answer"])

# blocking
result = await runtime.run_with_plan(plan, goal="Incident report")
```

The `goal` string is passed to the synthesiser and used for memory
context injection into agents — even though the plan shape is fixed, the
agents themselves still read from memory.

If a task fails mid-run and `on_failure="replan"`, the replan call does
go to the LLM — the bypass is for the *initial* plan only.

### 5. Sub-agents as tools — `SubAgentTool`

A different decomposition model from the orchestrator. Instead of a
separate planner LLM deciding the DAG upfront, **one main agent's ReAct
loop decides per step whether to delegate** and to whom. Use when the
path is exploratory — you don't know which specialist you'll need until
you've seen partial results.

```python
from tools.builtin.subagent import SubAgentTool

researcher = BaseAgent(config=researcher_config, ...)
analyst    = BaseAgent(config=analyst_config, ...)

main_agent = BaseAgent(
    config=AgentConfig(
        agent_id="coordinator",
        role="decides what to research and analyses results",
        system_prompt="...",
        allowed_tools=["delegate_research", "delegate_analyse"],
        max_subagent_depth=3,   # bounds the delegation chain
    ),
    tools={
        "delegate_research": SubAgentTool(researcher),
        "delegate_analyse":  SubAgentTool(analyst),
    },
    ...
)

async for event in main_agent.run_stream(goal):
    # Sub-agent events bubble up tagged with event.parent_agent_id so
    # renderers can indent or group them.
    # SUBAGENT_START fires before the sub's first event (payload:
    # task, invocation_id).
    # SUBAGENT_DONE fires after the sub's TASK_DONE (payload: success,
    # steps, confidence, answer, error, invocation_id).
    ...
```

When the main agent's LLM emits `{"action": "delegate_research", "args":
{"task": "..."}}`, the wrapped sub-agent runs its own ReAct loop with a
**fresh `WorkingMemory`**; the sub's final answer becomes the main agent's
next observation. Each delegation = a fresh sub run; cross-delegation
continuity flows through long-term memory (`MemoryManager.build_context(
agent_id=…)`), not through WM carry-over — same model as the
orchestrator's per-task agents.

**Crash-resume.** A delegation mints its own `run_id`, which reaches the
parent on the `subagent_start` event and is recorded on the action. If the
process dies mid-delegation, resuming the parent continues the sub-agent from
its own checkpoint instead of re-running it. Resuming is best-effort: with no
checkpoint store, no stored state, or a pre-0.13 checkpoint, the delegation
simply runs again. Execution is at-least-once either way — the step in flight
when the checkpoint was written is replayed, which `ActionState.attempts`
records.

Parallel delegation works via the existing `actions: [...]` shape:

```json
{
  "thought": "research and analyse can run in parallel",
  "actions": [
    {"tool": "delegate_research", "args": {"task": "find baseline metrics"}},
    {"tool": "delegate_analyse",  "args": {"task": "score recent incidents"}}
  ]
}
```

Both sub-agent streams interleave through a fan-in helper
(`harness/streaming.py:fan_in`) so the parent's event stream stays a
single sequence even when multiple sub-agents are working concurrently.

**Sub-agents as tools vs. Orchestrator — which to pick?**

| | Sub-agents as tools | Orchestrator |
|---|---|---|
| Plan timing | Per step (dynamic) | Upfront DAG |
| Who plans | The main agent's LLM | A separate planner LLM |
| Best for | Exploratory work, "I don't know what I need until I see partial results" | Known workflows (audits, ETL, scheduled jobs) |
| Replan-on-failure | Implicit — main agent reacts to sub's failure | Explicit `on_failure="replan"` |
| Recursion guard | `max_subagent_depth` on `AgentConfig` | N/A — DAG is flat |

Both are first-class. Most real systems combine them — the orchestrator
plans a high-level DAG, individual tasks within it use sub-agent tools
for finer dynamic decomposition.

### 6. Persistent chat sessions — `PersistentAgent`

`PersistentAgent` is a wrapper around a coordinator `BaseAgent`, not a new
agent constructor. Build agents, sub-agents, MCP tools, and auth exactly as
usual; then wrap the top-level coordinator to add durable chat/session state.

```python
from harness.persistent import PersistentAgent, SQLiteSessionStore

app = PersistentAgent(
    coordinator=coordinator_agent,
    session_store=SQLiteSessionStore("~/.agent-harness/sessions.sqlite"),
    memory=memory_manager,
    llm=llm,
    llm_registry={
        "fast": lambda: OpenAILLM(model="gpt-5.4-mini"),
        "deep": lambda: OpenAILLM(model="gpt-5"),
    },
    default_model="fast",
)

async for event in app.chat("I like the above; can you do X?", session_id="thread-1"):
    renderer.render(event)
```

`SQLiteSessionStore` keeps sessions on one machine. To share them between
workers or hosts, use `PostgresSessionStore` (`[postgres]` extra); it can
share a pool with the checkpoint store:

```python
from psycopg_pool import AsyncConnectionPool
from harness.postgres import PostgresCheckpointStore, PostgresSessionStore

pool = AsyncConnectionPool("postgresql://localhost/agents", open=False)
await pool.open()
session_store = PostgresSessionStore(pool=pool)
checkpoint_store = PostgresCheckpointStore(pool=pool)
```

Setup, resume and clean-up: [Shared state in Postgres](#shared-state-in-postgres).

Use `app.capabilities()` to inspect the already-wired coordinator,
sub-agents, and MCP tools. The demo exposes this with
`--show-capabilities`.

Model switching is session-scoped when an `llm_registry` is configured:

```python
await app.switch_model("thread-1", "coordinator", "deep")
await app.clear_model_override("thread-1", "coordinator")
```

Registry values are zero-argument factories. Model names `default`,
`reset`, and `clear` are reserved for clearing overrides in interactive
controls.

The durable session stores only `{agent_id: model_name}` overrides; the
transcript is unchanged. At the start of each turn, `PersistentAgent`
resets agents to their construction-time LLMs, then applies that session's
overrides. The facade assumes one active chat turn at a time for a given
`PersistentAgent` instance.

Persistent sessions also expose a small control surface for user interfaces:

```python
state = await app.session_state("thread-1")
print(state.tokens_in_total, state.tokens_out_total)
sessions = await app.list_sessions()
matches = await app.list_sessions(query="research")
cached = app.cached_memory_context("thread-1")
await app.save_to_memory("thread-1")   # reconcile pending turns, keep cache warm
await app.force_compact("thread-1")    # structural reorg (summary + trim + reconcile + evict)
app.forget_memory_cache("thread-1")
await app.clear_session("thread-1")    # clear transcript only; memory retained
await app.delete_session("thread-1")   # delete transcript only; memory retained
```

There is deliberately no `close()` method — the SQLite transcript is the
durable record, and any of `chat`/`save_to_memory`/`force_compact` on the
same `session_id` later will resume from it. To exit, just stop calling
`chat` (and let the process end).

For simple REPLs, `PersistentCommandHandler` maps slash commands to those
primitives and returns structured results:

```python
from harness.persistent_controls import PersistentCommandHandler

controls = PersistentCommandHandler(app)
result = await controls.handle("/sessions research", session_id=session_id)
if result.session_id:
    session_id = result.session_id
if result.text:
    print(result.text)
```

The command surface is defined once in `SLASH_COMMAND_SPECS` and exposed via
`slash_command_specs()`. Tab-completion in the demo binds those specs to
`prompt_toolkit` via `SlashCommandCompleter`:

```python
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from harness.persistent_completion import SlashCommandCompleter

session = PromptSession(
    history=FileHistory("~/.agent-harness/demo_history"),
    completer=SlashCommandCompleter(app, session_id_provider=lambda: session_id),
    complete_while_typing=False,  # Tab-triggered; doesn't query the store every keystroke
)
message = (await session.prompt_async("> ")).strip()
```

Name completion comes from the spec registry; session-id arguments call
`app.list_sessions(query=...)` (SQLite pushes the filter down to
`lower(session_id) LIKE ?` so per-keystroke cost stays bounded). Other UIs
(web autocomplete, fzf, IDE plugins) should consume `slash_command_specs()`
directly without importing the prompt_toolkit binding.

The demo uses that utility for:

- `/capabilities`, `/agents`, `/mcp` inspect wired agents and tools
- `/session` shows turns, context-pressure estimate, reconcile cadence, and summary
- `/usage` shows persisted total and last-run provider-reported token usage
- `/models` lists switchable model names when an LLM registry is configured
- `/model [agent_id] [model|default]` shows or changes a session-scoped model override
- `/background <agent_id> <task>` launches a sub-agent task in the background for the current process
- `/tasks [collect|cancel] [id|all]` lists background tasks, appends completed results to the transcript, or cancels running work
- `/sessions [query]` lists known session ids, optionally filtered by id text
- `/memory` shows the cached per-session memory context
- `/save` flushes turns after the last reconcile checkpoint into long-term memory **without** evicting the cached prior (foreground prefix stays warm)
- `/compact` forces a structural reorg — summary + trim + reconcile + cache evict — used when the transcript is bloating, not for routine "save"
- `/forget` evicts cached memory context so the next turn refetches it
- `/plan [on|off]` toggles plan-before-execute mode — see below
- `/switch <id>` resumes or creates a logical session id
- `/new [id]` starts a fresh session id and refuses to collide with an existing id
- `/clear` clears the current transcript/summary/counters; long-term memory is retained
- `/delete [id] confirm` deletes a transcript row; long-term memory is retained
- `/end` exits the demo — no auto-flush; call `/save` first if you want pending facts persisted

Background sub-agent tasks are process-local. They keep running while the
REPL/server process is alive; completed results become durable only when
collected into the session transcript with `/tasks collect <id|all>`.

Overlapping delegations to one sub-agent are safe as of 0.13: each invocation
runs on its own copy of the tool and its nested agent, so concurrent runs no
longer share working memory. What remains your responsibility is whether that
agent's **tools and LLM adapter** tolerate concurrent use — a tool holding a
single connection or a non-reentrant client still needs its own guarding.

When a `PersistentAgent` coordinator is wired with `SubAgentTool`s, it also
gets LLM-visible background tools automatically:

- `background_delegate_<agent_id>(task)` starts that sub-agent and returns a `task_id`
- `check_background_task(task_id)` reports status and any available result preview
- `collect_background_task(task_id)` returns the completed answer to the coordinator and appends it to the transcript

The regular `delegate_<agent_id>` tools remain blocking; background delegation
uses separate tool names so the model's intent is explicit in traces.

**Plan mode** (`/plan on`, or **Shift-Tab** at the prompt) gates each turn behind an approval step. The
coordinator's LLM produces a structured plan (`{summary, steps[]}`) before
any tools run; `PersistentAgent.chat` yields a `PLAN_PROPOSED` event so
the renderer can display it, then routes approval through
`harness.hitl.request_plan_approval` — the plan-specific sibling of the
primitive that already gates individual tool calls.

**Plan mode approves intent, not arguments.** Most realistic agent tasks
have args that can only be known at runtime — a URL discovered by a
search, a file path extracted from a directory listing, a row id from a
query. The planner is told to use concrete `args` only when the value
was user-supplied or otherwise knowable upfront; for everything else it
returns `args: null` (or omits the field), and the renderer shows
`args: (resolved at runtime)` instead of fabricating placeholder JSON.
The approval banner surfaces `dynamic_steps: N` alongside the summary so
the reviewer sees how many step args will be filled in during execution.
The approved-plan prior tells the executor explicitly that
`(resolved at runtime)` means *"derive the argument from your
observations of the prior step,"* not *"a value you must invent."*

Plan approval uses a focused HITL surface:

- `Enter` or `y` approves the plan and runs the ReAct loop with the plan injected as a pinned prior.
- `n` rejects; an `ERROR` event is yielded and **nothing is written to the session store** (cancelled turn = never happened, same as `Esc`-cancel).
- Free text becomes a correction — the planner re-runs with the feedback folded into the system prompt. Up to `_PLAN_REVISION_LIMIT` revision cycles before the gate yields a clean "revision limit reached" error.

Plan mode is off by default and persists per-session in SQLite, so the
preference survives process restart (and `/clear`, which is a transcript
reset, not a settings reset). Esc during plan generation or during the
HITL wait unwinds `asyncio.CancelledError` through the chat generator
cleanly — no partial plan written. The setting is on `SessionState.plan_mode_enabled`; flip it programmatically via `PersistentAgent.set_plan_mode(session_id, enabled)`.

**Press `Esc` during a turn to cancel it.** Every example that streams a
`BusEvent` loop wraps it in `ConsoleRenderer.render_stream(events, *,
terminal_event_type=...)` — one call that renders each event, captures
the top-level terminal (TASK_DONE / DONE), and listens for Esc on stdin.
The cancel raises `asyncio.CancelledError` through the agent's `await`
points, which propagates out of `PersistentAgent.chat` (and every other
stream) before `_finalize_turn` runs — so a cancelled turn writes
nothing to the session store, matching the standard chat-UX "cancelled
turn = never happened" semantic.

The underlying primitives in `harness/cancellation.py` are reusable for
any "run X but stop early on Y" pattern: `run_until_cancelled(coro, *,
trigger)` races a coroutine against an `asyncio.Event`,
`escape_listener(trigger)` is the prompt_toolkit Esc binding,
`consume_with_cancel(events, *, on_event)` is the renderer-agnostic
lower-level form for demos that need bespoke per-event handling (e.g.
`complex_sysaudit_demo.py` capturing a custom DONE payload). The Esc
binding is a no-op on non-TTY stdin, so the same code paths work for
pipe / file / CI input without conditional wiring.

Each chat turn gets a fresh `WorkingMemory`. Continuity comes from the
SQLite session state (rolling summary + recent messages) and normal
`MemoryManager` recall, not from carrying old ReAct scratchpads forever.

**Prefix-cache aware.** The full prompt stays byte-identical across plain
chat turns within a compaction window. Four things make that work:

1. The accumulated session transcript is sent to the coordinator as real
   `user`/`assistant` role messages — not folded into one inline-rendered
   text blob. Each turn extends the message list by exactly the previous
   turn's user+assistant pair plus the new user task.
2. Memory context (`MemoryManager.build_context` result) lives in a
   pinned user-message prior, **not in the system prompt**. The system
   prompt is now pure agent identity + tool list + ReAct format — purely
   static. Memory context is fetched once per session, cached on the
   `PersistentAgent`, and refreshed only at compaction or explicit
   "remember" signals.
3. **Compaction triggers on context-size pressure, not turn counts.**
   `compact_at_context_fraction=0.5` (default) reads the coordinator
   LLM's `input_token_budget` and fires when the transcript crosses
   ~50% of it. After compaction, `retain_context_fraction=0.15`
   keeps the newest messages that fit in ~15% of the input budget
   verbatim and folds older messages into the rolling summary.
   Chat-only sessions go thousands of turns between
   compactions; browser-heavy sessions compact when budget pressure
   actually warrants it.
4. **Background memory accumulation, foreground cache stability.**
   Every `async_reconcile_every_turns` turns (default 10), a
   non-blocking `write_run_end` samples the last N turn-pairs from the
   durable transcript and updates long-term memory — but does **not**
   evict the per-session memory cache. New facts are immediately
   visible to OTHER sessions; THIS session sees them at the next
   compaction (where the cache is already breaking for the summary
   refresh).

OpenAI's automatic prefix cache and Anthropic's `cache_control` markers
both match on longest-identical prefix. Together these four changes let
a typical session pay one cold compaction when the transcript actually
fills the context window, with warm cache hits on every turn in
between, while still accumulating memory in the background.

The legacy `reconcile_every_turns`, `compact_every_turns`, and
`compact_message_threshold` knobs have been **removed** — passing them
to `PersistentAgentConfig` is a clear `TypeError` rather than a silent
no-op so existing user code can be updated explicitly. Reconciliation
fires on (a) user-explicit `remember` / `prefer` / `always` / etc.
signals (immediate, evicts cache), (b) periodic background async path
(non-blocking, no eviction), or (c) compaction (with the summary LLM
call, evicts cache).

The demo stores local state under `~/.agent-harness` by default:

- `sessions.sqlite` for chat/session state
- `memory/semantic.sqlite` for semantic facts/preferences
- `memory/lance_episodic` for searchable episodic summaries

By default the demo uses `OpenAILLM` and requires `OPENAI_API_KEY`.
To run it with stored OpenAI subscription credentials instead:

```bash
python -m harness.cli login openai-codex
python examples/persistent_agent_demo.py --provider openai-codex
```

Or with stored Claude Code credentials:

```bash
python -m harness.cli login claude-code
python examples/persistent_agent_demo.py --provider claude-code
```

The wrapper owns cadence:

- session transcript is written every turn without an LLM;
- `MemoryManager.write_run_end(...)` runs synchronously only for explicit
  durable user signals such as "remember" / "prefer" / "always";
- background async reconciliation samples the durable transcript every
  `async_reconcile_every_turns` turns without evicting the current
  session's memory-context cache;
- session compaction runs under context pressure and updates the stored
  summary while trimming older transcript messages.

For MCP, put MCP tools on the coordinator or sub-agents before wrapping.
`PersistentAgent` does not special-case MCP auth; it preserves the existing
tool wiring model.

---

Event types by path:

| Event | Dispatch | Routed | Direct | Orchestrated | Pre-built |
|---|---|---|---|---|---|
| `DISPATCH` | ✓ | — | — | — | — |
| `ROUTE` | ✓ (simple) | ✓ | — | — | — |
| `THOUGHT` / `TOKEN` / `ACTION` / `OBSERVATION` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SUBAGENT_START` / `SUBAGENT_DONE` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `TASK_DONE` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PLAN` / `REPLAN` / `SYNTHESIS` / `DONE` | ✓ (complex) | — | — | ✓ | ✓ |
| `ERROR` | ✓ | ✓ | ✓ | ✓ | ✓ |

`TOKEN` events fire only when your LLM client exposes
`async def stream_complete(system, messages) -> AsyncGenerator[str, None]`.
Non-streaming clients still work — they emit the full response in one
`THOUGHT` event per step.

## Shared state in Postgres

By default state stays on one machine: checkpoints in files, sessions in
SQLite. `harness/postgres.py` moves runs and chat sessions into Postgres, so a
run can resume on another host and several workers can serve the same sessions.

**1. Install** — `pip install "react-agent-harness[postgres]"` (psycopg 3 and
psycopg-pool).

**2. Point it at a database** — any Postgres (local, RDS, Neon, Supabase). Pass
a DSN, or set `DATABASE_URL` and pass nothing. The stores create their `ah_*`
tables on first use, so that role needs `CREATE` on its schema the first time.
To keep them apart from your app's tables, set a schema in the DSN:
`postgresql://user:pass@host/db?options=-csearch_path%3Dagents`.

**3. Wire the stores** — one pool can serve both:

```python
from psycopg_pool import AsyncConnectionPool
from harness.persistent import PersistentAgent
from harness.postgres import PostgresCheckpointStore, PostgresSessionStore

pool = AsyncConnectionPool("postgresql://localhost/agents", open=False)
await pool.open()

runtime = AgentRuntime(..., checkpoint_store=PostgresCheckpointStore(pool=pool))
app = PersistentAgent(
    coordinator=coordinator_agent,
    session_store=PostgresSessionStore(pool=pool),
    memory=memory_manager,
    llm=llm,
)
```

For runs alone, `PostgresCheckpointStore("postgresql://…")` is enough; it opens
its own pool. Nothing else in your code changes.

**4. Run it**

- **Resume anywhere.** `runtime.resume_agent(ckp_id)` / `runtime.resume(key)` /
  `--resume <key>` work from any host that reaches the database. A run another
  worker is still driving raises `RunInUse`: a lease row, renewed while the run
  is live, lapses `lease_seconds` (default 30) after its owner dies.
- **History and fork** work as with the other log stores (see
  [The step log](#the-step-log)).
- **Clean up.** Finished runs delete their log (unless `keep_history=True`).
  Nothing expires on its own; run `await store.purge(days=7)` on a schedule to
  drop runs that were abandoned.
- **Shut down.** `await pool.close()` for a pool you made; `await store.close()`
  for one the store opened.
- **Sessions under load.** Each call is one transaction and counters change in
  SQL, so two workers on the same session never lose each other's turns.

**Upgrades.** The schema version is recorded in `ah_schema`; a harness older
than the database refuses to start rather than write to tables it doesn't know.

**Shared, not multi-tenant.** Everyone on a database sees the same sessions
and runs: ids are global and `list_sessions()` returns them all. To keep
tenants apart, give each its own schema (a pool per tenant, with
`?options=-csearch_path%3Dtenant_42`) or its own database.

**What stays on one machine.** Memory (semantic, episodic) uses its own
stores: `RedisSemanticStore` is the shared option there. Background tasks are
kept in the session store (see [Background tasks that outlive the
process](#background-tasks-that-outlive-the-process)).

## Parked runs: pause, approvals that free the worker, waits

A run can stop on purpose and continue later, on any host that reaches the
checkpoint store (`harness/parking.py`). It **parks** at a phase boundary:
records why, releases its lease, and ends its stream with a `PARKED` event.
`run` / `run_agent` / `resume_agent` return `{"parked": {...}, "ckp_id": ...}`
instead of an answer. Resuming is the ordinary resume from the step log, so
nothing that finished runs again.

**Parks go up, wakes come down.** Every run finishes, fails, or parks at its
root: the run a caller started (`run_agent`, `dispatch`, `run_stream(goal)`, a
background task). A sub-agent that parks parks its parent on that call; a plan
task that parks parks the plan, once its other ready tasks finish. Only the
root is listed in `parked()`, waking at the earliest time below it, on any event
below it, and with every approval below it. `wake_due`, `signal`, `answer` and
`pause` act on the root and reach the run that waits; one whose own time hasn't
come parks again at once. A sub-agent with no checkpoint store uses its
parent's, so it can park and resume.

**Who resumes a parked run.** You write one call, `run_stream` (or
`run_agent`), and it carries on to the answer through timed waits:

- **A timed wait is held in place.** A rate limit's `Retry-After`, or
  `wait(seconds=...)`, is waited on by the call that started the run, which
  then continues: the stream goes on past `PARKED` and `RESUMED`, and
  `run_agent` returns the result. Waiting costs memory only, not CPU, however
  long it is. The run is parked in the store meanwhile, so nothing is lost if
  the process stops. `AgentRuntime(hold_parked_seconds=)` caps the hold
  (None, the default, means no cap; 0 never holds, for a CLI that should exit
  and `--resume` later).
- **A wait for an event or an approval ends the stream** with `PARKED`.
  Whoever sends it resumes the run, from any process: `signal(event, payload)`
  from a webhook, `answer(...)` from your approval UI. In the process holding
  the run, they reach the held call instead.
- **A run whose holder stopped stays parked** (a crash, a deploy, a CLI that
  exited): nothing runs in the background to pick it up. Your app resumes it
  with `resume_stream(key)` / `--resume <key>`, which carries on a parked or
  crashed run from its log, when the user comes back or a job is retried.
  To pick them all up, call `await runtime.recover()` at boot ("After a
  crash", below).
- **Two resumers, one run.** The lease lets one drive it; the other gets
  `RunInUse`, and a resumer that read the run before the first finished it
  steps back rather than repeat it.
- **Background tasks** hold timed parks the same way
  (`PersistentAgentConfig.background_hold_seconds`); one left by a stopped
  process resumes at the session's next chat turn, or on signal / answer.

**Which runs are whose.** A store can be shared, so each run records two
things when it parks:

- **Its queue**, `AgentRuntime(queue="billing")` (default `"default"`). A
  runtime lists, signals and wakes only its own queue's runs.
- **Its pipeline**: a fingerprint of the agent's id, prompt and tools (a
  plan's: all its agents'). The runtime rebuilds the run from its own code on
  resume, as a Temporal worker does, so if that code changed (a deploy that
  renamed a tool, edited a prompt, added a plan agent) resuming raises
  `PipelineChanged` instead of carrying on with the wrong pipeline.
  `resume(key, allow_changed=True)` resumes it anyway.

A pipeline you build by hand, outside a runtime, can be resumed only by the
code that built it. Register it with a runtime to have any worker resume it.

**Pause.** `await runtime.pause(ckp_id)` from any process, or `agent.pause()`
in process. The run parks after its current phase (a tool already running
finishes first); `await runtime.resume_agent(ckp_id)` continues it.

**Rate limits.** A model call or tool call that fails with a 429 / overloaded
error (after the SDK's own retries) parks until the provider's
`Retry-After`, or `AgentConfig.rate_limit_backoff_seconds` (60) when it doesn't
say. Waking it makes the same call again; in a parallel step, calls that already
ran aren't repeated. The agent catches it, so no model client, tool or MCP
server needs a wrapper. It covers the model API, APIs a tool calls, and a remote
MCP server's HTTP transport. An MCP tool that reports a failure as an error
*result* (`isError`) still goes to the model, since there's no status to read.
`AgentConfig(park_on_rate_limit=False)` restores the old behaviour. In a
sub-agent or a plan task it parks the root, as above.

Anything else the agent calls can park the run too, by raising
`ParkRun(until=..., event=..., reason=...)`: for example, a model client that
stops at a spend cap or outside business hours.

**Runs nobody is holding** (serverless, scheduled jobs, a holder that
stopped): call `await runtime.wake_due()` from cron. It resumes every parked
run in the queue whose time has come (`recover()`, below, also continues
crashed ones). It's safe on several workers: a run's lease lets only one
resume it.

**Drain on shutdown.** `runtime.running()` lists the agent runs this runtime is
driving; `await runtime.drain(timeout=30)` pauses them all and returns once
they've parked, so a deploy or scale-down hands them to the next worker instead
of killing them mid-step:

```python
loop.add_signal_handler(signal.SIGTERM, lambda: asyncio.create_task(runtime.drain(30)))
```

**Approvals that free the worker.** An approver that can't answer now sends the
request on (a ticket, a message, a page) and raises `ApprovalDeferred`. The run
parks with the request; the worker is free. When someone answers:

```python
from harness.parking import ApprovalDeferred

async def approver(req):
    await tickets.open(req.approval_id, req.tool, req.args)   # your system
    raise ApprovalDeferred

runtime = AgentRuntime(..., approver=approver, checkpoint_store=store)
parked = await runtime.run_agent("payer", "refund order 42")
# later, from the webhook that receives the answer:
await runtime.answer(parked["ckp_id"], approval_id, approved=True)   # or correction="..."
```

Resuming without an answer asks the approver again.

**Waits.** A tool raises `ParkRun(until=<unix time>, event=<name>)` to park
the run; `tools.builtin.wait.WaitTool` (`wait(seconds=, until=, event=)`) lets
the model do it, optionally capped with `WaitTool(max_seconds=...)`. Then:

```python
await runtime.signal("payment_received", {"order": 42})   # resumes runs waiting for it
await runtime.wake_due()                                 # resumes runs whose time came; run on a schedule
await runtime.parked()                                   # what's parked, and why
```

The wait call returns the signal's payload, or that the time came.

**Where it works.** Pausing from outside, `parked`, `signal` and `wake_due`
need a store that indexes parked runs: `FileCheckpointStore` or
`PostgresCheckpointStore` (Redis doesn't). A run parks only if every run above
it can: with no checkpoint store, or under a `PersistentAgent` chat turn (which
doesn't park; approvals there block as before), a deferred approval is a
rejection (the gate fails closed) and a wait or rate limit is an error.
Background tasks park (below). `purge` keeps parked runs however old.

### After a crash

A run the runtime starts is indexed before it does anything, and stays
indexed until it ends, so a run whose process died (a crash, a kill, a deploy
without `drain`) can always be found and continued from its log. Nothing runs
in the background to do it: your app does, in one of two ways.

**Name the work: `run_id=`.** Pass the id of whatever caused the work, and a
retry continues it instead of doing it again:

```python
# a queue consumer: redelivery after a crash carries the same message id
result = await runtime.run_agent("payer", msg.body, run_id=msg.id)
```

`run_agent(_stream)`, `run(_stream)` and `run_with_plan(_stream)` take it. With
the same `run_id`:

| The run | The call |
|---|---|
| doesn't exist | starts it |
| crashed, parked, or failed (an error, not an answer) | continues it from its log |
| finished | returns its answer without running again (`"replayed": True`) |
| is running in another process | raises `RunInUse` |
| exists with a different goal | raises `RunIdConflict` |

Take the id from the event that caused the work, so that a retry is that same
event arriving again: a queue message id, an `Idempotency-Key` header, a
webhook's delivery id, `refund-order-42`. In a chat, use the user's message
id, not the chat id: each message is new work. For work you want done again
(a "regenerate" button), use a new id. Without a `run_id` every call is a new
run; a finished run's answer is kept only for an explicit `run_id`, and
`purge` clears those after `days`.

**Or pick them up at boot: `recover()`.** A restarted process needn't know
any ids, `run_id` or not: the store does.

```python
await runtime.recover()   # once, at startup
```

It continues this queue's runs left by a stopped process (indexed as running,
with a free lease) and timed parks that have come due, and returns their
results by key. It skips runs live in another process, runs whose pipeline
changed (`PipelineChanged`), and events or approvals still awaited. A Postgres
lease outlives a killed owner by up to `lease_seconds`, so a quick restart
finds its own runs still leased: `recover()` waits that long once and tries
them again (`wait_for_leases=False` doesn't). `runtime.unfinished()` lists
the runs that haven't ended, running or parked.

Nobody is streaming a recovered run, so its result goes back from `recover()`,
by key; to tell a user, start the run with a `run_id` you keep with your own
record of who asked (a run's key is `"<run_id>:<agent_id>"`, or the `run_id`
itself for an orchestration).

**Supervisors and exit codes.** A process that runs one job can exit with
`harness.parking.exit_code(result)`: 0 answered, 75 parked (`EX_TEMPFAIL`:
not done, try later), 1 failed. Your supervisor or scheduler retries it, and
the same `run_id` continues the run.

### Background tasks that outlive the process

A `PersistentAgent` background task (`background_delegate_<agent>`,
`/background`) runs its sub-agent on its own copy while the chat carries on.
Its record — status, answer, the sub-agent's run key, why it's parked — is kept
in the session store: `InMemorySessionStore`, `SQLiteSessionStore` and
`PostgresSessionStore` all keep them, so any worker on the same store can list,
check, collect or cancel a task. (A custom store without
`save_background_task` / `load_background_task` / `list_background_tasks` keeps
them in the process, as before.)

When the sub-agent has a checkpoint store that keeps a log (file or Postgres),
its task can also park and survive a restart:

```python
await app.answer_background_task(session_id, task_id, approval_id, approved=True)
await app.signal_background_tasks("payment_received", {"order": 42})
await app.wake_background_tasks()      # each chat turn wakes its own session's
await app.recover_background_tasks()   # when a worker starts
```

- **Approved by the person in the chat.** By default
  (`PersistentAgentConfig(background_approvals="chat")`) a task's gated call
  parks and waits for the person: each chat turn starts with an
  `APPROVAL_PENDING` event for it, `/tasks` lists it, and the person answers
  with `/tasks approve <task_id>`, `/tasks deny <task_id>` or
  `/tasks approve <task_id> <guidance>` (skip the call and steer instead). A UI
  calls `app.pending_approvals(session_id)` and `answer_background_task(...)`.
  The model can't answer: there's no tool for it. `"inherit"` uses the
  sub-agent's own approver, or the terminal prompt, as before.
- **Parked.** A deferred approval, a wait or a pause parks the task:
  `/tasks` shows it as `parked` with what it waits for. The calls above resume
  it, and its result is collected as usual.
- **Recovered.** `recover_background_tasks` resumes tasks still marked running
  whose process stopped, from the sub-agent's run log. A task a live worker is
  still driving is left alone: its lease refuses the resume.
- **Cancelled anywhere.** A parked task is cancelled at once; one running in
  another process is asked to pause and is cancelled at its next step. A task
  nobody is driving any more (its process stopped) is cancelled at once, so a
  stuck `running` task can always be cleared.
- **Left behind without a run log.** `recover_background_tasks` marks a task
  failed when the process on this machine that was running it is gone; one
  started on another host is left for `cancel`.

## Editors and other clients (Agent Client Protocol)

`harness.acp` serves a `PersistentAgent` over the
[Agent Client Protocol](https://agentclientprotocol.com), so any ACP client
can drive it: Zed, JetBrains IDEs, Neovim and Emacs plugins, terminal clients.
The client starts the agent as a subprocess and talks JSON-RPC on stdio. The
agent itself doesn't change: wire it as usual and point the server at a
function that returns it (or an awaitable of it, or an async context manager
yielding it, for wiring that owns MCP connections).

```bash
pip install "react-agent-harness[acp,anthropic]"
agent-harness serve                          # the built-in agent: what a client runs
agent-harness serve myapp.wiring:build_agent # your own agent
```

`python -m harness.acp module:attr` is the same server without the CLI.

The built-in agent (`harness.default_agent`, a starting point to copy) picks
its model with `--provider` (or `AH_PROVIDER`): `anthropic` (default) or
`openai` with an API key, or `openai-codex` / `claude-code` with your own login
from `agent-harness login …`, for running it yourself. Anything you ship to
other people should use an API key. `--model` (or `AH_MODEL`) picks the model.
Each provider needs its extra next to `acp` or `tui`: `anthropic`, `openai`, or
`http` for the two logins.

In Zed, add it under `agent_servers` in `settings.json`:

```json
"agent_servers": {
  "agent-harness": {
    "type": "custom",
    "command": "agent-harness",
    "args": ["serve"],
    "env": {"ANTHROPIC_API_KEY": "..."}
  }
}
```

Give the full path to `agent-harness` if Zed doesn't see your shell's PATH
(a virtualenv or pyenv).

What the client sees:

| Harness | ACP |
|---|---|
| a chat turn (`PersistentAgent.chat`) | `session/prompt`; the answer arrives as a message, thoughts as thought chunks |
| an action and its observation | one tool-call row (`in_progress`, then `completed` / `failed`) with the output |
| a gated tool call | `session/request_permission`: allow once, allow for this session, always allow (saved to your policy file), reject |
| plan mode | modes `default` / `plan`; the plan arrives as plan entries and is approved through a permission request |
| slash commands | advertised to the client; `/switch`, `/new`, `/delete` and `/end` belong to the client's own session controls |
| sessions | `session/list`, and `session/load`, which replays the transcript |
| Esc | `session/cancel`: the turn stops and nothing from it is written to the session |
| context usage | usage updates (tokens in context / window size) |

**Steering.** A message sent while a turn is running guides that turn instead
of queueing behind it: it is read before the turn's next step
(`PersistentAgent.steer`), and its prompt answers when the turn ends. Sent too
late to be read, it runs as a follow-up turn; cancelling discards it. Clients
that know the harness can call the `_harness/steer` extension directly.

Notes:

- The answer streams as it is written: the server turns on the coordinator's
  `stream_tokens` (only its own mapper reads the token events). `--no-stream`,
  or `HarnessAcpAgent(app, stream_answer=False)`, sends it whole at the end.
- Anything that writes to stdout while the agent serves (a tool's `print`, a
  library, a subprocess) goes to stderr instead: stdout carries the protocol.
- One turn runs at a time: a prompt for another session waits for the running
  turn, since one `PersistentAgent` drives one coordinator.
- An agent built with its own `approver=` keeps it; the client is asked only
  where nothing else would answer. `PersistentAgent(plan_approver=...)` does
  the same for plan approval in your own frontend.

### The terminal client

`agent-harness chat` is a full-screen terminal client for any ACP agent. It
starts the agent as its own process, so the window only draws and the agent
only works:

```bash
pip install "react-agent-harness[tui,anthropic]"    # or [tui,openai]; [tui,http] for a login
agent-harness chat                                  # the built-in agent (ANTHROPIC_API_KEY)
agent-harness chat --provider claude-code           # with your Claude Code login
agent-harness chat --session <id>                   # reopen a session
agent-harness chat myapp.wiring:build_agent         # your own agent
agent-harness chat --command "other-agent --acp"    # any ACP agent
```

`python -m harness.tui` is the same client without the CLI.

What you see, top to bottom:

- the conversation, which sticks to the bottom as it grows: `›` your
  messages, dim `∴` thoughts (sub-agents labelled), the answer as markdown;
- one row per tool call: `⏺` running, `✓` done, `✗` failed or rejected, with
  its output folded underneath (click a row, or ctrl+o for all);
- when the agent asks, a bar with numbered options (`1` allow once … `4`
  reject; `y` / `n` work too; Esc declines);
- the input box, and a status line with the session, mode, context use and
  how long the turn has been working.

| Key | Does |
|---|---|
| Enter / ctrl+j | send / new line |
| ↑ ↓ | previous / next message you sent |
| Tab | complete a slash command |
| Esc | decline the question shown, else cancel the turn |
| shift+tab | plan mode on / off |
| ctrl+o / ctrl+t | expand all tool rows / hide thoughts |
| ctrl+c | quit |

A message sent while the agent works is shown as `↳ …` and steers the
running turn. `/new` starts a session and `/switch <id>` opens one; every
other slash command goes to the agent. The existing
`examples/persistent_agent_demo.py` and `ConsoleRenderer` are unchanged.

## Console rendering

`ConsoleRenderer` handles all `BusEvent` types with consistent label
and truncation formatting so event-loop boilerplate stays out of your
scripts.

```python
from harness.console import ConsoleRenderer, trunc

renderer = ConsoleRenderer(
    truncate=140,          # max chars for long text fields
    sep_char="─",          # separator character
    sep_width=72,          # separator width
    agent_label_width=16,  # width of [agent_id] column
    show_tokens=False,     # True to print TOKEN events inline
)

async for event in runtime.dispatch_stream(goal):
    renderer.render(event)   # handles every EventType
```

For events with custom section headers (e.g. a "PROJECT HEALTH REPORT"
block), handle that event yourself and skip `render` for it — the
renderer is additive:

```python
async for event in runtime.run_stream(goal):
    if event.type == EventType.DONE:
        renderer.sep("═")
        print("MY CUSTOM HEADER")
        renderer.sep("═")
        print(event.payload["answer"])
    else:
        renderer.render(event)
```

`trunc(s, n)` is exported for standalone use when you need to truncate
a string to `n` characters with a trailing `…`.

## Working memory budget

`AgentConfig.working_memory_max_tokens` controls per-agent eviction. **Default
is `None` — auto-derived from the LLM's context window at runtime** so the
threshold adapts when you swap models (the 1.05M `gpt-6.1-sol` default gets ~836K of WM
headroom; the 1M `claude-sonnet-5-6` default gets ~787K; a tiny 8K fallback gets ~6K).
Concretely the WM compacts at `0.8 × llm.input_token_budget`, leaving 20%
headroom for system prompt, memory context, tool schemas, and tokeniser
variance.

OpenAI adapters default to `gpt-6.1-sol`; Anthropic adapters default to
`claude-sonnet-5-6`. Their context windows use the documented model limits:
[1,050,000 tokens for the GPT-6 series](https://developers.openai.com/api/docs/models/all)
and [1,000,000 for the Claude 5 series](https://platform.claude.com/docs/en/models/overview).
OpenAI documents a separate 500K default for its Codex and ChatGPT Work apps;
the harness uses the model maximum. Input budgets reserve output capacity
and safety slack. Explicit model and context overrides remain supported.

Each shipped adapter (`OpenAILLM`, `AnthropicLLM`, `ClaudeCodeLLM`,
`OpenAICodexLLM`) exposes `context_window` and `input_token_budget`
properties driven by a per-provider lookup table. For models the table
doesn't know (new releases, fine-tunes), pass `context_window=N` explicitly:

```python
llm = OpenAILLM(model="gpt-7-preview", context_window=256_000)
# or hard-cap WM independent of the LLM:
AgentConfig(..., working_memory_max_tokens=16_000)
```

Counting defaults to a `chars/4` heuristic (stable for code/JSON/text within
~10–20% of real BPE counts, zero deps). For exact counts plug your own
counter into `WorkingMemory` directly:

```python
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
wm = WorkingMemory(llm=..., token_counter=lambda s: len(enc.encode(s)))
```

## Cost tracking

The harness deliberately **does not maintain a pricing table** — tables go
stale, and per-org rollups don't belong in an SDK. Token counts come from the
provider authoritatively (free). Dollars are optional and follow this
precedence, per call:

**1. Gateway header (recommended).** Route the OpenAI client through LiteLLM
proxy, Helicone, OpenRouter via `base_url=...` and `OpenAILLM` reads
`x-litellm-response-cost` / `x-cost-usd` / `x-helicone-cost-usd` from the
response automatically. Real cost, gateway-maintained pricing.

```python
llm = OpenAILLM(model="gpt-4o-mini", base_url="https://my-litellm/v1")
```

**2. `cost_fn(usage) -> float`** — caller-supplied. For when you hit a
provider directly and want a local pricing function:

```python
def my_pricing(usage):
    rates = {"gpt-4o-mini": (0.15e-6, 0.60e-6)}     # (input, output) USD/token
    served = usage.get("model", "")
    for prefix, (in_rate, out_rate) in rates.items():
        if served.startswith(prefix):
            return usage["tokens_in"] * in_rate + usage["tokens_out"] * out_rate
    return 0.0

llm = OpenAILLM(model="gpt-4o-mini", cost_fn=my_pricing)
```

**3. Neither.** Tokens still flow on every call (visible via `last_usage` and
in OTEL span attributes when OTEL is enabled). `cost_usd` is just omitted. No
crash, no surprise charges from a stale rate table.

`AgentRuntime` wires a fresh `BudgetGuard` per run and calls
`llm.set_budget(guard)` automatically (duck-typed; safe if the adapter
doesn't support it). When `max_total_cost_usd` is exceeded, the next
`BudgetGuard.check()` raises and aborts the run. The final `DONE` event
payload carries `cost_usd` and `elapsed_seconds` at the top level:

```python
async for event in runtime.dispatch_stream(goal):
    if event.type == EventType.DONE:
        print(f"${event.payload['cost_usd']:.4f} in {event.payload['elapsed_seconds']:.1f}s")
```

Cost ceiling fires on the *next* `check()` (start of next ReAct step or
orchestrator batch), not synchronously mid-call — accept this for 0.0.1, the
guard's job is preventing runaway loops, not bounding individual calls.

### Token limits + per-call-site breakdown

`GuardrailConfig.max_input_tokens` / `max_output_tokens` cap raw token
usage independently of dollar cost. This is the only enforcement available
to subscription-auth runs (`ClaudeCodeLLM`, `OpenAICodexLLM`) — those tiers
don't expose pricing, so cost stays 0 and only token caps can fire.

```python
runtime = AgentRuntime(
    ...,
    guardrail_config=GuardrailConfig(
        max_total_cost_usd=2.0,
        max_input_tokens=100_000,
        max_output_tokens=20_000,
    ),
)
```

Per-call-site attribution lives on the terminal event's `budget` payload
— a snapshot of spending bucketed by the LLM slot that ran each call.
The runtime tags classifier / router / planner / synthesizer calls
automatically; ReAct agent calls go into the totals but don't get a
bucket. So `cheap` (used for both `classifier_llm` and `router_llm`) and
`premium` (used for `planner_llm`) report separately even though one is
the same physical LLM instance shared across slots:

```python
async for event in runtime.dispatch_stream(goal):
    # Routed (simple) goals terminate with TASK_DONE; orchestrated goals
    # with DONE. Both carry the same ``budget`` shape.
    if event.type in (EventType.TASK_DONE, EventType.DONE):
        budget = event.payload["budget"]
        print(f"total: in={budget['tokens_in']} out={budget['tokens_out']} "
              f"${budget['cost_usd']:.4f}")
        for slot, stats in budget["breakdown"].items():
            print(f"  {slot}: in={stats['tokens_in']} out={stats['tokens_out']}")
```

The same `budget` dict is attached to `runtime.run(...)` and
`runtime.dispatch(...)` return values under the `budget` key, so blocking
callers don't need to read events.

Anthropic / Claude Code adapters count input tokens as the *total* that
hit the wire (non-cached + cache-creation + cache-read), so token caps
reflect actual consumption regardless of cache hit rate. Cost calculation
via `cost_fn` still respects cache pricing.

### Evals via the trace recorder

There's no shipped evals framework — opinions on scorers, judge models,
and golden-set management belong outside the orchestration core. The
[trace recorder](#trace-recorder--replay--local-viewer) already writes
per-event token/cost/latency to JSONL, so a few lines of glue cover most
in-house eval setups:

```python
import json
from harness.trace import record_trace

# 1. Record traces while running a fixture set.
for fixture in fixtures:
    async for _event in record_trace(
        runtime.dispatch_stream(fixture["input"]),
        path=f"runs/{fixture['id']}.jsonl",
    ):
        pass

# 2. Score offline by replaying.
def score_run(path: str, expected: str) -> dict:
    answer = ""
    budget = {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "breakdown": {}}
    for line in open(path):
        event = json.loads(line)
        if event["type"] in ("done", "task_done"):
            answer = event["payload"].get("answer", "")
            budget = event["payload"].get("budget", budget)
    return {
        "success": expected.lower() in answer.lower(),
        **budget,  # tokens_in, tokens_out, cost_usd, breakdown
    }
```

Plug in your own scorer (exact-match, LLM-judge, semantic similarity) on
top. External tools like Braintrust, LangSmith, and Weave are
purpose-built for this and ingest the same JSONL shape directly.

## Tool execution

Tools that shell out (`kubectl`, `curl`, `sh -c …`) should not run inside the
agent process. `ExecutorBridge` provides a controlled subprocess launcher with
two backends, and an OS sandbox for the native one.

### What every backend enforces

- **Tool allowlist** — set at startup; the LLM cannot extend it.
- **Wall-clock timeout** per call. The native executor kills the tool's whole
  process group, so nothing it started outlives the call.
- **Output size cap** (default 1 MiB, configurable), applied while reading.

### `backend="none"` (default) — Rust executor

Routes each call through the compiled Rust binary at `executor/`. Adds
process-level isolation (a tool crash cannot reach the agent) and a scrubbed
environment (only `PATH` is forwarded). Without a `sandbox` policy the tool can
read and write anything you can and reach any host: add one (below) to confine it.

```bash
cargo install --path executor   # installs ah-executor to ~/.cargo/bin
```

```python
from harness.executor_bridge import ExecutorBridge, ExecutorConfig, ExecutorTool

# binary_path auto-discovered from PATH via shutil.which("ah-executor")
bridge = ExecutorBridge(ExecutorConfig(
    allowed_tools=("kubectl", "curl"),   # "shell" is opt-in only
))

kubectl_tool = ExecutorTool("kubectl", "kubectl", bridge, arg_key="args")
```

### The OS sandbox: confine a tool without Docker

A `SandboxPolicy` says what each tool may touch. `ah-executor` (0.1.0+) enforces it
with the operating system's own mechanism: no daemon, no image, milliseconds per call.

```python
from harness.executor_bridge import ExecutorBridge, ExecutorConfig, ExecutorTool, SandboxPolicy

bridge = ExecutorBridge(ExecutorConfig(
    allowed_tools=("shell",),
    cwd="/path/to/project",
    sandbox=SandboxPolicy(
        write=(".",),           # the project folder (the default)
        read=("~/.pyenv",),     # extra read+exec paths; the system's are added
        network=False,          # the default
        cpu_seconds=60,
    ),
))
shell = ExecutorTool("shell", "shell", bridge)
```

| | macOS | Linux |
|---|---|---|
| Mechanism | Seatbelt (`sandbox-exec`, deny by default) | Landlock (the executor confines itself; the tool inherits it) |
| Files | read / write per the policy | read / write per the policy |
| Network off | all network | every internet socket (TCP, UDP, ICMP, raw): a seccomp filter, plus Landlock's TCP rules when the kernel has them |
| Kernel | any | Landlock ABI 3 (Linux 6.2+); newer ABIs add hardening, see below |
| `cpu_seconds` | yes | yes |
| `memory_mb` | not enforced: refused unless `best_effort` | yes (address space) |

- **Allowed by default:** the system's programs, libraries and settings (read and
  execute), file metadata (`stat`: names and sizes, not contents), `/dev/null`, and a
  private `TMPDIR` (one per bridge; `tmp=False` to drop it). Nothing in your home
  folder: add what a tool needs to `read` (a pyenv, a virtualenv, `~/.gitconfig`).
- **Fails closed.** The bridge asks the binary what it supports at startup and
  refuses to build if the policy can't be enforced: an executor older than 0.1.0
  (it would ignore the policy), an OS with no sandbox, Landlock missing or older than
  ABI 3, or, with network off on Linux, an executor without the seccomp filter (older
  than 0.1.1, or a CPU other than x86_64 / aarch64). The executor checks again on
  every call. With `best_effort=True` a partly enforced policy runs, and the result's
  `sandbox` field says what applied; one that can't be enforced at all is still refused.
- **Negotiated with the kernel (Linux).** What the policy says is required. On top of
  it the executor asks for every Landlock feature it knows and the kernel applies what
  it has; nothing in a policy depends on them:

  | Landlock ABI | Linux | Adds | If missing |
  |---|---|---|---|
  | 3 | 6.2 | the file rules | refused (unless `best_effort`) |
  | 4 | 6.7 | TCP rules, on top of the seccomp filter | runs |
  | 5 | 6.10 | device ioctls refused outside the write paths | runs, `no ioctl-dev` |
  | 6 | 6.12 | no signals to, or abstract unix sockets of, processes outside | runs, `no scope` |

- **Every result says what confined it:** `"seatbelt"`, `"landlock(abi=6)+seccomp"`
  (network off), `"landlock(abi=4, no ioctl-dev, no scope)+seccomp"`, `"none"`.
- **When the tool exits,** anything it left running in the background is killed.
- **Not covered:** Windows; syscall filtering beyond the network filter; a process that
  starts its own session (`setsid`) escapes the group kill, though not the sandbox.
  For untrusted code from the internet, use the Docker backend or a VM.

### `backend="docker"` — real OS-level isolation

Each tool call runs in a fresh Docker container. Provides network isolation,
read-only filesystem, and memory/CPU limits. The Rust binary is not used in
this mode. Requires Docker daemon on the host.

```python
from harness.executor_bridge import ExecutorBridge, ExecutorConfig, ExecutorTool

bridge = ExecutorBridge(ExecutorConfig(
    allowed_tools=("kubectl",),
    backend="docker",
    docker_image="bitnami/kubectl:latest",
    docker_network="none",      # no outbound network
    docker_memory="256m",
    docker_cpus="1.0",
    docker_read_only=True,
))

kubectl_tool = ExecutorTool("kubectl", "kubectl", bridge, arg_key="args")
```

The `shell` tool (dict-style args) works with both backends:

```python
shell_tool = ExecutorTool("shell", "shell", bridge)
# LLM calls: {"action": "shell", "args": {"cmd": "jq '.name' data.json"}}
```

### Command rules: allow, ask or deny by what's in the command

The sandbox limits what a command can *touch*; rules decide which commands run at all,
which need a human, and which are refused. A rule is a sequence of words matched against
the command (the first word against the program's name):

```python
from harness.command_rules import CommandRules, Rule

rules = CommandRules(
    [
        Rule(("git", ("status", "diff", "log")), "allow"),   # a tuple: alternatives
        Rule(("git", "push"), "deny", reason="pushes go through CI"),
    ],
    default="ask",   # a command no rule matches
)
git = ExecutorTool("git", "git", bridge, arg_key="args", rules=rules)
shell = ExecutorTool("shell", "shell", bridge, rules=rules)
```

- **Decisions.** `deny` is refused before anything runs, with the reason as the
  observation (`Denied by policy: pushes go through CI`). `ask` goes through the normal
  approval gate, even for a tool not in `hitl_tools`. `allow` runs (still sandboxed).
  Every matching rule counts and the strictest wins: deny > ask > allow. A tool listed
  in `hitl_tools` asks on every call whatever the rules say.
- **`allow` and `ask` match as an exact prefix**: `git status` allows `git status -s`,
  not `git -C elsewhere status`. **`deny` matches its words in order anywhere after the
  program**, so flags can't hide them: `("git", "push")` denies `git -C x push` (and
  `git log --grep push`: a deny errs towards denying).
- **Shell command lines** (`shell` tool) are split into their commands, through `&&`,
  `||`, `;`, `|`, `&`, newlines, subshells, `if`/`while` bodies, `FOO=1` prefixes and
  redirects; the line gets its strictest part, so `git status && git push` is denied.
  Anything the split can't see through is at least `ask`: `$( )`, backticks,
  here-documents, `for`/`case` blocks, a command name from a variable, and programs
  that run other commands (`sh -c`, `env`, `sudo`, `xargs`, `timeout`, `find -exec`, ...).
- **Any tool can decide per call** by defining `decide(args) -> (decision, reason)`; the
  agent's approval gate consults it. A `decide` that raises asks a human.

Rules are not a security boundary: programs run other programs in ways no word list sees
(`git -c alias.x=push x`, `python -c`, a `Makefile`). Confine with the sandbox, and prefer
an allowlist (`default = "ask"` or `"deny"`) over a list of things to deny.

### Policy files

The whole setup (tools, sandbox, rules) can live in a TOML file instead of code:

```toml
# agent-policy.toml
cwd = "../myproj"               # relative to this file
default = "ask"                 # for commands no rule matches: allow | ask | deny
timeout_ms = 60000
max_output_bytes = 1000000

[sandbox]                       # SandboxPolicy for every tool (`sandbox = false`: none)
write = ["."]                   # relative to cwd
read = ["~/.gitconfig"]
network = false
cpu_seconds = 60

[tools.git]                     # the model calls it with {"args": ["status"]}
[tools.rg]
[tools.pytest]
sandbox = { memory_mb = 2048 }  # merged over [sandbox]
[tools.fetch]
program = "curl"                # when the tool's name isn't the program's
sandbox = { write = [], network = true }
[tools.shell]                   # `sh -c`: the model sends {"cmd": "..."}
shell = true

[[rule]]
pattern = ["git", ["status", "diff", "log"]]
decision = "allow"
match = [["git", "status", "-s"]]   # checked when the file loads
not_match = [["git", "push"]]

[[rule]]
pattern = ["git", "push"]
decision = "deny"
reason = "pushes go through CI"
```

```python
from harness.exec_policy import load_exec_policy

policy = load_exec_policy("agent-policy.toml")
agent = BaseAgent(
    config=AgentConfig(
        agent_id="dev",
        role="works in the project",
        system_prompt="...",
        allowed_tools=[*policy.tools],   # hitl_tools not needed: rules decide who asks
    ),
    tools=policy.tools,
    ...
)
```

- Tools with the same effective sandbox share one bridge.
- **Mistakes are errors at load**, naming the file and key: unknown keys (`netwrok`),
  bad decisions, missing paths, a rule whose `match` / `not_match` examples don't hold,
  an executor that can't enforce the sandbox.
- **The file must be out of the agent's reach.** One inside a sandbox `write` path is
  refused: the agent could rewrite its own policy for the next run. Keep it next to the
  project, not in it (or narrow `write`).


## Tests

```bash
pytest
```

The Postgres store tests run only against a database you point them at:

```bash
docker run -d --rm -e POSTGRES_PASSWORD=test -p 55432:5432 postgres:16-alpine
AH_TEST_POSTGRES_DSN=postgresql://postgres:test@localhost:55432/postgres pytest tests/test_postgres_stores.py
```

## MCP Tools

Connect any [MCP](https://modelcontextprotocol.io)-compatible server and its
tools become available to agents — no wrapper code needed.

```bash
pip install -e ".[mcp]"
```

```python
from mcp import StdioServerParameters
from tools.mcp import MCPServerConnection

params = StdioServerParameters(
    command="npx",
    args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
)

async with MCPServerConnection(params, server_name="filesystem") as conn:
    conn.register_tools(tool_registry)          # bulk-register all discovered tools
    agents.register(AgentConfig(
        agent_id="explorer",
        role="explores the filesystem",
        system_prompt="...",
        allowed_tools=conn.tool_names,           # auto-populated from MCP server
    ))
    result = await runtime.run("list files in /tmp")
```

Supports **stdio**, **SSE**, and **streamable-HTTP** transports. The
`MCPServerConnection` context manager handles the full lifecycle —
connect, discover, and cleanup.

### Auth options

Pick the provider that matches how your MCP server authenticates:

| Provider | When to use |
|---|---|
| `StaticMCPAuth` | Literal header/env values you have in hand |
| `BearerMCPAuth` | A single bearer token string |
| `ApiKeyMCPAuth` | API-key headers backed by environment variables |
| `OAuthMCPAuth` | Bearer token cached in the shared `auth.json` file |
| `BrowserOAuthMCPAuth` | Full OAuth 2.0 + PKCE flow with browser login |

**API keys backed by env vars** — generic, no vendor coupling:

```python
import os
from tools.mcp.auth import ApiKeyMCPAuth, StreamableHttpServerParams
from tools.mcp import MCPServerConnection

auth = ApiKeyMCPAuth({
    "DD-Api-Key": "DD_API_KEY",
    "DD-Application-Key": "DD_APP_KEY",
})
params = StreamableHttpServerParams(url="https://mcp.datadoghq.com/")

async with MCPServerConnection(params, server_name="datadog", auth=auth) as conn:
    conn.register_tools(tool_registry)
```

**Browser-based OAuth (PKCE) for hosted MCP servers**:

```python
from tools.mcp.auth import BrowserOAuthMCPAuth, StreamableHttpServerParams
from tools.mcp import MCPServerConnection

auth = BrowserOAuthMCPAuth(
    server_url="https://mcp.example.com/",
    provider_name="mcp:example",
    client_id="abc123",         # from the provider's developer console
    client_secret="shh",        # optional (PKCE-only flows omit)
    scopes=["read", "write"],
)
params = StreamableHttpServerParams(url="https://mcp.example.com/")

async with MCPServerConnection(params, auth=auth) as conn:
    conn.register_tools(tool_registry)
```

First connect opens the browser, captures the redirect on
`http://127.0.0.1:8765/callback`, persists tokens to
`~/.agent-harness/auth/auth.json` (chmod 0600), and refreshes them
transparently on every subsequent run. Register your OAuth app with that
redirect URI.

Servers that support RFC 7591 dynamic client registration work without
supplying `client_id` — the MCP SDK registers a fresh client on first
connect.

**Cached OAuth from the auth.json file** (for tokens you already minted
elsewhere):

```python
from tools.mcp import OAuthMCPAuth, MCPServerConnection

auth = OAuthMCPAuth.from_auth_file(
    "~/.agent-harness/auth/auth.json",
    provider="my-service",
)
```

See `examples/mcp_demo.py` for local stdio MCP and `examples/mcp_auth_demo.py`
for authenticated remote MCP.

## OpenTelemetry Tracing

Visualize agent runs in Jaeger, Datadog, or any OTEL-compatible backend.

```bash
pip install -e ".[otel]"
```

One flag enables tracing:

```python
runtime = AgentRuntime(
    agent_registry=agents,
    tool_registry=tools,
    memory=memory,
    llm=llm,
    enable_otel=True,           # ← that's it
)
```

Span hierarchy:

```
[run]  goal="Fetch httpbin.org/json..."
  ├── [plan]         task_count=2
  ├── [task]         agent=researcher, task_id=t1
  │     ├── thought  "I need to fetch..."
  │     ├── action   tool=http_fetch
  │     └── thought  "Got the response..."
  ├── [task]         agent=researcher, task_id=t2
  │     └── thought  "Extracting title..."
  └── [synthesis]    confidence=0.95
```

Local Jaeger setup:

```bash
# Start Jaeger (OTLP on :4318, UI on :16686)
docker run -d --name jaeger \
  -p 16686:16686 -p 4318:4318 \
  jaegertracing/all-in-one:latest

# Run your agent
OPENAI_API_KEY=sk-... python examples/openai_demo.py

# View traces at http://localhost:16686
```

The OTEL hook is a side-channel on the existing `Tracer` — the in-memory trace
is always available via `result["trace"]` regardless of whether OTEL is enabled.
Zero overhead and zero imports when `enable_otel=False`.

## Trace recorder + replay + local viewer

For local debug and post-mortem inspection without an OTEL backend, the
harness ships a JSONL trace recorder and a stdlib-only HTML viewer. Wrap
any streaming call:

```python
from harness.trace import record_trace, replay

async for event in record_trace(runtime.dispatch_stream(goal), "run.jsonl"):
    ...  # your normal handling
```

Each `BusEvent` is flushed per-line, so a partial trace survives a crash.
View the trace in your browser:

```bash
agent-harness trace view run.jsonl     # opens http://127.0.0.1:8765/
```

The viewer is a single embedded HTML page — vertical timeline, filter by
agent / event type / text, expandable per-event JSON. No build step, no
external services.

Replay a trace through `ConsoleRenderer` (great for grepping or piping
into another script):

```bash
agent-harness trace replay run.jsonl
agent-harness trace replay run.jsonl --realtime --speed 2.0
```

Programmatic replay yields reconstructed `BusEvent` objects:

```python
async for event in replay("run.jsonl", realtime=False):
    ...  # reuse the same loops you write for live streams
```

This is complementary to OTEL — OTEL is for production observability and
long-term storage in Jaeger/Datadog; the JSONL recorder is for local
debugging, sharing reproductions, and replaying past runs.

## Vision / multimodal agents

A message's `content` is a string or a list of parts, and every LLM client (Anthropic,
Claude Code, OpenAI, Codex) sends image parts as that provider's own image blocks:

```python
from harness.llm.content import image_part, image_url_part, text_part

reply = await llm.complete(None, [{"role": "user", "content": [
    text_part("What does this architecture diagram show?"),
    image_part(png_bytes, "image/png"),          # or image_url_part("https://…/arch.png")
]}])
```

`image_part` checks the type (PNG, JPEG, GIF, WebP) and size (5 MB, Anthropic's limit).
Blocks already in a provider's shape are read too: OpenAI's `image_url` (what
`fetch_image` returns) and Anthropic's `image` with a `source`.

`WorkingMemory` accepts `str | list` content, so a tool's image reaches the model in a
ReAct loop on any provider.

```bash
pip install -e ".[openai,http]"
```

```python
from tools.builtin.fetch_image import FetchImage

tools.register(FetchImage())

agents.register(AgentConfig(
    agent_id="vision_agent",
    role="fetches images and describes their visual content",
    system_prompt="Use fetch_image to retrieve images — you can see them directly.",
    allowed_tools=["fetch_image"],
    working_memory_max_tokens=16_000,   # images use ~500 tokens each in budget
))

result = await runtime.run_agent("vision_agent", "describe https://example.com/photo.jpg")
```

`FetchImage` downloads the URL, base64-encodes the body, and returns an OpenAI
`image_url` content block. The agent appends it to `WorkingMemory` as a content
list; the LLM receives the actual image. `OBSERVATION` events and the
summarization LLM see `[image]` as a placeholder so text-only paths are never
handed raw base64.

Image token budget: a fixed `500` token estimate per image block (conservative
mid-point of GPT-4o `auto` detail range). Override with a real counter if you
need exact figures.

## Trajectory capture and RLHF

Every agent run automatically logs its full `WorkingMemory` message history as
a `"trajectory"` tracer event. Wire `InMemoryAnnotationStore` to collect and
rate trajectories:

```python
from harness.annotation import InMemoryAnnotationStore

store = InMemoryAnnotationStore()
runtime = AgentRuntime(..., annotation_store=store)

await runtime.run_agent("my_agent", "task")

# drain unrated trajectories
for annotation in store.list_unrated():
    print(annotation.agent_id, annotation.answer, annotation.confidence)
    store.rate(annotation.annotation_id, rating=0.9)          # 1.0 = ideal

# export to training pipeline
training_data = store.list_all()
```

`Annotation` fields:

| Field | Type | Description |
|---|---|---|
| `messages` | `list[dict]` | Full `WorkingMemory` trajectory — system prompt, every thought, tool call, observation, and final answer |
| `answer` | `str` | Agent's final answer (`""` on failure) |
| `confidence` | `float` | Agent's self-reported confidence `[0, 1]` |
| `steps` | `int` | ReAct steps taken |
| `error` | `str` | `""` on success; failure reason otherwise |
| `summarization_count` | `int` | Number of `WorkingMemory` compression passes |
| `rating` | `float \| None` | Human rating `[0, 1]` — `None` until rated |
| `correction` | `str \| None` | Human-supplied correct answer when `rating < 1` |

Trajectory capture fires in a `finally` block — it records on success, on
max-steps exhaustion, and on crash. Swap `InMemoryAnnotationStore` for any
backend that implements the same interface (`write`, `get`, `list_all`,
`list_run`, `list_unrated`, `rate`, `count`).

## Human-in-the-Loop (HITL)

Gate specific tool calls behind an interactive CLI prompt. Opt-in per agent via
`hitl_tools`; zero overhead when unused. No extra dependencies — checkpoints
are stored as JSON files by default.

```python
agents.register(AgentConfig(
    agent_id="file_agent",
    role="manages files",
    system_prompt="...",
    allowed_tools=["read_file", "write_file", "delete_file"],
    hitl_tools=["write_file", "delete_file"],   # these two require human approval
))

# AgentRuntime auto-creates a FileCheckpointStore when hitl_tools are present.
runtime = AgentRuntime(...)
await runtime.run_agent("file_agent", "clean up the logs directory")
```

Checkpoints are written to `~/.agent-harness/checkpoints/` by default.
Override the directory:

```python
from harness.checkpoint import FileCheckpointStore

runtime = AgentRuntime(..., checkpoint_store=FileCheckpointStore("/var/lib/myapp/ckp"))
```

For Redis-backed storage (shared across processes or machines):

```python
import redis.asyncio as aioredis
from harness.checkpoint import RedisCheckpointStore

client = aioredis.from_url("redis://localhost:6379", decode_responses=True)
runtime = AgentRuntime(..., checkpoint_store=RedisCheckpointStore(client))
```

For storage that is shared and kept (`pip install react-agent-harness[postgres]`):

```python
from harness.postgres import PostgresCheckpointStore

runtime = AgentRuntime(..., checkpoint_store=PostgresCheckpointStore("postgresql://localhost/agents"))
```

Redis entries expire after 24h; Postgres keeps a run until the agent finishes
it or `await store.purge(days=7)` clears it, so a long run can resume on
another host days later. See [Shared state in Postgres](#shared-state-in-postgres).

When the agent calls `write_file` or `delete_file` a prompt appears:

```
────────────────────────────────────────────────────────────
  HITL Approval Required
────────────────────────────────────────────────────────────
  Tool:  delete_file
  Args:  {"path": "/var/log/app.log"}
  Agent: file_agent  step=2
  Run:   3f7a1b2c-...:file_agent
  ID:    a1b2-c3d4
────────────────────────────────────────────────────────────
  y = approve once  |  a = allow 'delete_file' for session  |  A = always allow 'delete_file'  |  n = reject  |  <text> = steer
  Ctrl-C to pause. Resume: python my_script.py --resume 3f7a1b2c-...:file_agent
────────────────────────────────────────────────────────────
  Approve? [y/n/a/A/correction]:
```

**Prompt semantics:**

| Input | Effect |
|---|---|
| `y` / `yes` | Tool runs once |
| `n` / `no` | Tool skipped; agent sees a rejection observation |
| `a` / `allow` | Tool runs **and** added to session allow-list; no further prompts for this tool (or command prefix for shell-like tools) |
| `A` / `always` | Tool runs **and** a user-scoped allow rule is stored in `~/.agent-harness/policies/tool_policy.json` |
| any other text | Correction: tool skipped, text injected into `WorkingMemory` as a user message; LLM self-corrects on the next step |

For shell-like tools (`shell`, `bash`, `run`, `exec`), `a` and `A` allow the
**first word** of the command — e.g. approving `shell git commit ...` allows
all `git` commands in that scope but still prompts for `shell rm ...`.
Persistent rules are user-local, not repo files. Manage them with:

```bash
agent-harness policy list
agent-harness policy revoke <rule-id>
agent-harness policy clear
```

**Wall-time budget** is suspended while waiting for input — human think-time
does not count against `max_wall_time_seconds`.

**Gating does not depend on durability.** A tool listed in `hitl_tools` is
always gated; with no checkpoint store configured you still get the prompt,
you just don't get crash-resume.

### Step-level checkpointing

Enable crash-resume independent of HITL:

```python
AgentConfig(
    agent_id="long_runner",
    ...
    checkpoint_every=1,   # any value > 0 makes AgentRuntime create a store
)
```

With either built-in store, every phase transition is recorded (see *The step
log* below), so `checkpoint_every` only asks `AgentRuntime` to create a store.
A custom store that only implements `read` / `write` / `delete` keeps the old
behaviour: one snapshot, rewritten before every N-th step and every HITL
prompt. Resume works with `runtime.resume(key)` either way.

### Checkpoint namespacing

Each agent writes to its own key so orchestrated runs never overwrite each other:

| Path | Checkpoint key | Stored at |
|---|---|---|
| Single-agent (`run_agent`, `run_routed`) | `<run_id>:<agent_id>` | `~/.agent-harness/checkpoints/<run_id>:<agent_id>.log` |
| Orchestrated (`run`, `run_stream`) | `<run_id>` (orchestrator) + `<run_id>:<task_id>:<agent_id>` (each task) | one file per task, one file for the orchestrator |

Orchestrated agent keys carry the **task id** because a plan may name the same
agent for two tasks; keyed only by agent id, both would write to one file and
overwrite each other.

The orchestrator checkpoint stores the goal, the *current* plan (replanning
replaces it), a `TaskState` per planned task, and the replan count. Per-task
status — `pending / running / done / failed / skipped` plus a durable attempt
counter — is what lets a task interrupted mid-flight resume from its agent's
own position rather than restarting. It is written at each task transition and
deleted on clean `DONE`.

### Crash / Ctrl-C resume

A checkpoint is a `RunState` (`harness/runstate.py`): where the run is (`step`
plus a `think / approve / act / observe` phase), the actions of the current
step with per-action status, the full `WorkingMemory`, the budget so far, and —
if it failed — why.

Resuming is not a separate code path: the loop loads the state and keeps
advancing it, so a run that died partway through a batch of approvals comes
back knowing which calls were already approved and which tools already ran.

Recorded spending is restored, so a resumed run cannot start its budget over.
The exception is a run that failed *because* of the budget — restoring the
guard that just tripped would fail again at the same point, so the raised
`GuardrailConfig` is allowed to take effect instead.

### The step log

With `FileCheckpointStore`, `RedisCheckpointStore` or `PostgresCheckpointStore`, an agent run is an
append-only log (`harness/runlog.py`), one record per phase transition and one
per tool result as it lands. Each record holds the `RunState` and the working
memory added since the record before (in full after summarization, and every
20 records). So:

- **A crash loses nothing that finished.** Resume continues from the last
  transition: a model response, or any tool result that landed, is not redone.
- **A torn write is harmless.** Files get one `write` + `fsync` per record; a
  partial last line is dropped on load. Orchestrator snapshots are written to a
  temporary file and renamed into place.
- **One owner per run.** Driving a run takes a lease: an `flock` the OS releases
  when the process dies, or a Redis `SET NX PX` or a Postgres row with an
  expiry, renewed while the run is live.
  A second resume of a run that is still going raises `RunInUse`.
- **History and fork.** Set `keep_history=True` on the agent to keep a finished
  run's log. `await runtime.history(ckp_id)` lists `{seq, at, step, phase}`;
  `await runtime.fork(ckp_id, seq)` starts a new run from that record and
  returns its ckp_id, for `runtime.resume_agent(...)`. Nothing before `seq`
  runs again; the original log is untouched.

**Tool calls interrupted by a crash.** A call that was started but whose result
was not recorded may or may not have taken effect. Each tool says what to do:

```python
class Charge:
    name = "charge"
    accepts_idempotency_key = True   # execute(..., idempotency_key=...) on every attempt
    on_resume = "rerun"              # default: run again (with the same key)

class SendEmail:
    name = "email"
    accepts_idempotency_key = True
    on_resume = "check"              # ask the tool first
    async def already_done(self, key, args):
        return await outbox.receipt(key)   # not None → used as the result, not re-sent

class Transfer:
    name = "transfer"
    on_resume = "ask"                # the approver decides whether to run it again
```

The key is the same on the first attempt and every retry
(`<ckp_id>:<step>:<index>`), so an API that takes idempotency keys drops the
repeat. Read-only tools need nothing: running them again is harmless.

`tests/test_crash_resume.py` crashes a run at every record it writes, including
midway through a batch of parallel calls, resumes it, and checks the answer and
memory match a run that never crashed and that keyed and checked tools took
effect exactly once.

> **Checkpoints from before 0.13 cannot be resumed.** They predate per-action
> and per-task status, so there is no honest way to reconstruct where such a
> run actually was; `runtime.resume()` raises `LegacyCheckpointError` rather
> than guessing. Checkpoints are short-lived by design —
> `FileCheckpointStore.purge_old` defaults to 7 days, `RedisCheckpointStore`
> expires after 24h, and `PostgresCheckpointStore.purge` defaults to 7 days.

**What the banner prints:**

- **Single-agent run**: `--resume <run_id>:<agent_id>` — restores just that agent.
- **Orchestrated run**: `--resume <run_id>` — restores the full orchestration.

```
  Run interrupted — checkpoint saved.
  Resume: python my_script.py --resume 3f7a1b2c-...
```

**Auto-resume — no script changes required.** When `checkpoint_store` is
configured, `dispatch_stream` and `run_stream` detect `--resume <key>` in
`sys.argv` automatically. Your existing script resumes transparently:

```bash
python my_script.py --resume 3f7a1b2c-...
```

The runtime detects the flag, loads the checkpoint, and streams events
identically to a fresh run. Scripts need zero resume-specific code.

For **explicit control** — streaming resume or blocking resume:

```python
# streaming (same event sequence as the original run)
async for event in runtime.resume_stream("3f7a1b2c-..."):
    ...

# blocking
result = await runtime.resume("3f7a1b2c-...:file_agent")  # single-agent
result = await runtime.resume("3f7a1b2c-...")              # orchestrated
```

Both `resume_stream` and `resume` auto-detect the checkpoint type (agent vs
orchestrator) from the stored data and call the right path.

If you need the resume key from `sys.argv` directly:

```python
from harness.checkpoint import maybe_resume_key

key = maybe_resume_key()   # returns None if --resume is absent
```

**Orchestrated resume** skips completed tasks (injects their stored results
directly into the synthesis step) and re-runs only the tasks that had not yet
finished. If an individual agent's HITL checkpoint is still on disk, that agent
is resumed at its saved step rather than re-run from scratch.

### Correction steering and replanning

When the human types a correction instead of y/n:

- **Single-agent run**: correction is injected as a `user` message in
  `WorkingMemory`. The LLM sees it on the next think step and self-corrects
  without replanning. Suitable for redirecting tool choice or adjusting
  parameters.
- **Orchestrated run**: the correction steers only the current agent. Because
  the orchestrator checkpoint records task results as they complete, a full
  `runtime.resume(run_id)` after the agent finishes will continue the remaining
  tasks with correct upstream context.

The `annotation_store` and `checkpoint_store` are independent — both can be
wired simultaneously for RLHF data collection with HITL review.

## Async steering

HITL is synchronous — it only fires when a gated tool is about to run. For
out-of-band course-correction (HTTP handler, supervisor agent, file watcher,
or a human typing in the terminal), each `BaseAgent` exposes a
non-blocking `steer(text)` method. Items are drained at the **top of each
ReAct iteration**, before the per-step checkpoint write and before the
next think, then appended to `WorkingMemory` as a `Human guidance: <text>`
user message. The LLM sees them on the next think and adjusts. One
`HUMAN_GUIDANCE` `BusEvent` fires per drained item.

Why a queue instead of writing straight to `WorkingMemory`: `steer()` is
synchronous and callable from any coroutine; `WorkingMemory.append` is
async (eviction can call the LLM). The queue is the producer/consumer
boundary, enforces step-boundary delivery, and keeps WM single-writer.

### Programmatic API (always available)

```python
agent.steer("skip the legal database, use academic sources only")
```

Fires immediately; the agent picks it up at the next step boundary.
Worst-case latency = remaining tool time + next-think time.

### Sources via factory (so orchestrated agents are reachable)

`BaseAgent` and `AgentRuntime` both accept `steering_source_factory` — a
callable `(agent) -> async ctx mgr`. The agent enters the source on
`run_stream`, exits on completion. No live-agent registry; agents the
runtime constructs internally still get steering.

Two built-in factories:

```python
from harness.steering import file_steering_factory, stdin_steering_factory

# 1. File-based — one file per agent, polled for appends (no shared resource)
runtime = AgentRuntime(
    ...,
    steering_source_factory=file_steering_factory(
        "/tmp/ah-{run_id}-{agent_id}.steer"
    ),
)
# Steer from any other terminal:
#   echo "wrap up and synthesise" >> /tmp/ah-<run_id>-researcher.steer

# 2. Stdin-based — single shared StdinRouter with prefix routing
runtime = AgentRuntime(
    ...,
    steering_source_factory=stdin_steering_factory(),
)
# At the terminal:
#   researcher: skip the legal db, focus on academic
#   writer:     keep the report under 500 words
#   *:          stop after this step
```

Single-agent stdin runs accept lines with no prefix. Multi-agent runs
require `agent_id: text` (or `*: text` for broadcast); unknown or
unprefixed lines print a stderr hint and are discarded.

The stdin factory's underlying `StdinRouter` is started/stopped
automatically — the runtime detects the factory's async-context-manager
shape and wraps `dispatch_stream` / `run_stream` / `run_routed_stream`
around it. Ref-counted so nested calls (`dispatch_stream → run_stream`)
don't double-start the router.

### HITL coordination

When a `StdinRouter` is active, HITL calls `router.claim_next_line()`
**before** printing its approval banner — the next stdin line resolves
HITL's pending Future and bypasses pub/sub. After resolution, subsequent
lines route to steering subscribers normally. When no router is active,
HITL falls back to a standalone `prompt_toolkit` session, ensuring consistent
key-bindings (like Enter-submits and Alt-Enter/Ctrl-J-newline) across both paths.

### Constraints

- Steering arrives **between steps**, never mid-tool, never mid-think.
  Tools that are already running complete; the LLM stream that's
  already producing completes; guidance lands at the next safe boundary.
- Guidance queued **after** the LLM emits `action: "finish"` is lost —
  the agent already decided it's done.
- Crash between drain and next checkpoint write → the queued items are
  in the persisted WM. Crash between checkpoint write and next drain →
  lost; re-steer after `--resume`.

See `examples/complex_sysaudit_demo.py` for stdin steering across three
agents alongside HITL on the shell tool.

## AgentConfig reference

| Field | Default | Description |
|---|---|---|
| `agent_id` | required | Unique identifier for the agent |
| `role` | required | Plain-English description used by the planner for agent selection |
| `system_prompt` | required | Base system prompt for the agent |
| `allowed_tools` | required | Tool names the agent may call |
| `skills` | `[]` | Reusable prompt/context bundles attached to this agent; skills do not grant tools |
| `max_steps` | `10` | Maximum ReAct iterations before the run is terminated |
| `max_wall_time_seconds` | (guardrail) | See `GuardrailConfig` |
| `memory_context_enabled` | `True` | Prepend relevant long-term memory to the system prompt |
| `confidence_from_llm` | `True` | Use the `confidence` field from the LLM response; set `False` to always return `1.0` |
| `working_memory_max_tokens` | `None` (auto-derive from `llm.input_token_budget × 0.8`; pass an int to hard-cap) | Token budget for in-context working memory before rolling summarisation kicks in |
| `max_observation_chars` | `20_000` | Character cap for model-facing tool observations appended to working memory; event payloads keep the original result. Set `0` to disable |
| `hitl_tools` | `[]` | Tool names that require human approval before execution |
| `checkpoint_every` | `0` | Write a crash-resumable checkpoint every N steps; `0` disables periodic checkpoints |
| `stream_tokens` | `False` | Emit `TOKEN` events as the LLM streams. Disabled by default — enable if you want to render partial output in real time: `AgentConfig(..., stream_tokens=True)` |
| `reasoning_effort` | `None` (adapter/provider default) | Per-agent reasoning depth override. Supported values depend on the provider; set it once on the LLM adapter to apply across all calls instead. |
