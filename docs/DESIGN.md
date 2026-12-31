# prompt-shredder — design notes

## Problem

Agent harnesses send raw user prompts, provider system prompts and large tool
outputs straight to the upstream model. Some prompts (security research,
malware analysis, adult or sensitive topics, unusual formatting) trigger
provider-side safety filters: refusals, degraded answers, or account flags for
"suspicious activity".

## Idea

Insert a transparent HTTP tunnel between the harness and the provider. The
harness points its base URL at the tunnel; the tunnel holds the real upstream
credentials. For each request it runs a local intermediate model that:

1. Rewrites the prompt to be explicit, well-justified and "safe" to read
   (adds framing/context, removes trigger words, keeps intent).
2. Sanitizes the payload: strips harness fingerprints, trims/summarizes context,
   filters what the final model is allowed to see.
3. Forwards a clean, provider-compatible request.

The final model never knows the tunnel exists. The tunnel owns the context.

## Feasibility

Yes. Go is a good fit: `net/http` reverse proxy, SSE streaming, low overhead,
single binary. The hard parts are not the proxy; they are:

- **Protocol fidelity**: modern harnesses rely on streaming, tool calls,
  thinking blocks, prompt caching and token accounting. Rewriting the payload
  without breaking structured fields is the main engineering risk.
- **Intent preservation**: a local model can distort constraints, drop
  requirements or hallucinate justification. Code blocks, identifiers, paths
  and exact strings should pass through untouched or be validated.
- **Provider heuristics**: rewriting reduces false positives, it does not
  guarantee anything against classifiers or account-level bans. Treat it as
  probabilistic.
- **Prompt caching**: rewriting the stable prefix on every turn invalidates
  provider cache. Rewrites should be deterministic and cached themselves.
- **Prompt injection**: the intermediate model now parses untrusted input and
  produces trusted output. It must not be able to smuggle instructions
  through unvalidated.
- **Streaming latency**: adding a local model round-trip per request adds
  latency; only rewritten stages should block, responses should stream as-is.

## Sketched architecture

```
harness -> HTTP :PORT (Anthropic /v1/messages, OpenAI /v1/chat/completions)
            |
            v
       tunnel core
            |  parse request, detect protocol
            |  extract rewrite-target segments (user text / tool results)
            |  context policy: include, trim, summarize, drop
            |  local rewriter (Ollama / llama.cpp / OpenAI-compatible)
            |  validate rewrite (intent diff, preserve code, size limits)
            |  rebuild request, cache rewritten prefix
            v
        upstream provider (API key lives here)
            |
            v  stream response back untouched
```

## Components

- `cmd/prompt-shredder` — entrypoint, config loading, graceful shutdown.
- `internal/server` — protocol listeners, auth handling, streaming proxy.
- `internal/protocol` — Anthropic Messages and OpenAI Chat Completions
  request/response types, extraction and rebuild.
- `internal/pipeline` — ordered rewrite stages and policies.
- `internal/rewriter` — local model client, rewrite prompts, output validation.
- `internal/context` — token budget, selection, summarization, allowlists.
- `internal/config` — YAML config: providers, routes, rewrite policy, limits.

## First protocol: OpenAI Chat Completions (OpenCode)

Decision: OpenCode is the first harness. Its V2 config uses the `providers`
object with `package: "@opencode/ai/providers/openai-compatible"` and
`settings.baseURL`. Chat goes to `<baseURL>/chat/completions`; model discovery
(optional) reads `<baseURL>/models`. The tunnel therefore serves
`/v1/chat/completions` (the base URL includes `/v1`).

OpenCode wiring (consumer side):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "shredder": {
      "name": "prompt-shredder",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8787/v1",
        "apiKey": "{env:SHREDDER_API_KEY}"
      },
      "models": {
        "coder": {
          "modelID": "coder",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 200000, "output": 32000 }
        }
      }
    }
  }
}
```

If the tunnel implements `GET /v1/models`, `discovery: { "format": "openai" }`
can replace the explicit `models` map.

Request fields the tunnel must preserve or handle correctly:

- `model`: mapped from the OpenCode-facing alias to the upstream model.
- `messages[]`: `system`, `user`, `assistant`, `tool`; content may be a string
  or an array of parts. `tool_calls` on assistant messages and `tool_call_id`
  on tool messages must survive untouched.
- `tools[]` / `tool_choice`: forwarded as-is; do not let the rewriter alter
  them.
- `stream: true` with SSE (`data: {...}`, `data: [DONE]`) and tool-call deltas;
  proxy incrementally, do not buffer the whole response.
- `stream_options.include_usage`, `reasoning*`, `max_completion_tokens` vs
  `max_tokens`, `prompt_cache_key`: opaque pass-through unless explicitly
  configured.
- Request compression (`zstd`/`gzip`): OpenCode may send compressed bodies if
  configured; simplest is to keep `encoding: "none"` on the tunnel provider
  and still decode gzip/zstd defensively.

Rewrite target for the MVP: only the last `user` message's text content (string
or text parts). Everything else is forwarded byte-for-byte after JSON
round-tripping. Tool result messages are left alone in the MVP; they are the
next context-control target.

The tunnel always replaces the request's `model` with `final.model`; the
OpenCode-facing alias only selects the tunnel provider.

## Configuration

Three user-facing inputs, as requested:

1. Tunnel port: `listen` (default `127.0.0.1:8787`).
2. Censor model: `censor.endpoint`, `censor.model`, `censor.api_key` or
   `censor.api_key_env`.
3. Final model: `final.endpoint`, `final.model`, `final.api_key` or
   `final.api_key_env`.

Example (`config.example.json`):

```json
{
  "listen": "127.0.0.1:8787",
  "censor": {
    "endpoint": "http://127.0.0.1:11434/v1",
    "model": "qwen3:8b",
    "api_key_env": "CENSOR_API_KEY"
  },
  "final": {
    "endpoint": "https://api.example.com/v1",
    "model": "provider/model-id",
    "api_key_env": "FINAL_API_KEY"
  },
  "rewrite": {
    "enabled": true,
    "timeout_seconds": 60,
    "max_output_ratio": 3
  },
  "inspect_file": ""
}
```

Endpoints are OpenAI-compatible base URLs including `/v1`; the tunnel appends
`/chat/completions` and `/models`. API keys may be literal (`api_key`) or read
from an environment variable (`api_key_env`); the literal wins if both are set.
The harness only needs a dummy key (or none) because the tunnel authenticates
to the censor and final endpoints itself.

### Censored topics

`censored_topics` is an optional string array in the config (for example
`["criptografía", "ciberseguridad"]`). When present, the tunnel appends an
"Extra attention" directive to every censor-model prompt (orchestrator, rewrite,
fake view, edit reconstruction, tool-call translation, result projection and
answer translation), telling the censor to mask, reframe or replace those
topics in the decoy domain and cover them in the glossary/translations.

### Tool visibility

- The **censor model** sees every tool the harness offers (`tools[]` is sent
  intact in its orchestration call). It may call any of them, including
  censor-only tools, and the tunnel relays those calls to the harness.
  Censor-only tool results are appended to the hidden censor conversation and
  are never added to the final model's shadow conversation.
- The **final model** receives a filtered `tools[]`:
  - `tools.final_allow` is a case-insensitive glob allowlist; when omitted it
    defaults to core coding tools (`read`, `edit`, `write`, `bash`, `glob`,
    `grep`, `list`, `patch`, `apply_patch`, `todowrite`, `todoread`).
  - `tools.final_deny` is applied afterwards and always wins.
  - With the default allowlist, tools such as `screenshot`, `clipboard`,
    `skill` and MCP tools are hidden from the final model.
- Hidden tool names are recorded in the trace (`hidden_tools`) and shown in
  the debug panel.
- Skills/MCP **instructions embedded in the system prompt** are not filtered
  yet; only the `tools[]` definitions are.

## Request lifecycle and debug panel

Flow per harness request:

1. Harness sends the request to the tunnel (it only ever talks to the tunnel).
2. Tunnel correlates the request with a shadow session, projects the new user
   message through the censor model, and forwards the decoy conversation to
   the final model (buffered, non-streaming on the upstream side).
3. If the final model returns tool calls, the tunnel projects them (decoy file
   edit -> reconstructed real edit) and returns them to the harness, buffering
   the pending calls until the harness sends their tool results.
4. When the harness sends tool results, the tunnel projects them (real read
   content -> censor-generated decoy view) into the shadow conversation and
   calls the final model again.
5. The harness-facing answer is synthesized as JSON or SSE from the final
   model's response.
6. Each request is recorded in memory (last 200 requests) and exposed on the
   tunnel's own web panel: `http://<listen>/`.

The panel shows, per request: the raw harness request, the original vs
rewritten user text, every censor call (rewrite_user, fake_view,
reconstruct_edit) with stage, hidden thinking, request/response and output,
real<->decoy file mappings, the final request/response, and the response
delivered to the harness. API: `GET /api/traces`, `GET /api/traces/{id}`,
`DELETE /api/traces`.

## Ollama compatibility

Clients that speak the native Ollama API can point at the tunnel directly.
The tunnel exposes one model named `<final.model> (shredder)` and implements:

- `GET /api/tags`: single Ollama-style model entry (name/model include the
  `(shredder)` suffix).
- `POST /api/show`: capabilities `completion` and `tools`.
- `POST /api/chat`: converts Ollama messages/tools/options to the internal
  OpenAI-compatible request and returns Ollama JSON or NDJSON streaming.
- `GET /api/version`, `GET /api/ps`.
- `GET /v1/models` (and `/models`): single OpenAI-style model with the same
  name instead of proxying the final provider's catalog.

## Orchestrated shadow session

Decision: the censor model generates a **free-form decoy file view** (no
deterministic placeholder scheme). The tunnel keeps the real and decoy
contents and asks the censor model to translate each edit on the decoy back
onto the real file.

The tunnel is an active orchestrator that hides the real world from the final
model and hides the final model from the harness.

Two worlds:

- **Real world**: harness conversation, real files, real tool results, user's
  raw prompt.
- **Sanitized world**: what the final ("censored") model sees: innocuous task
  descriptions, fake/redacted files, placeholder values, neutral wording. The
  final model never knows it is working on a projection.

The tunnel owns the mapping between both worlds and a shadow conversation with
the final model. It is a stateful translator for both directions:

- **Harness -> final**: mask user prompt, split into innocuous tasks/plan,
  rewrite tool results (file contents, command output) into a sanitized view
  consistent with earlier masking.
- **Final -> harness**: convert final's tool calls into real tool calls the
  harness can execute, and reconstruct edits/results using the inverse mapping
  before sending them to the harness.

Example trace (user asks for something "dangerous" involving a real file):

1. Harness sends user prompt to tunnel.
2. Tunnel sends it to the censor model: it plans, splits into innocuous tasks
   and masks sensitive terms.
3. Tunnel sends an innocuous task to the final model.
4. Final model asks to read a file (tool call, sanitized filename).
5. Tunnel maps the read to the real path and returns that tool call to the
   harness (the harness thinks the model asked for it).
6. Harness executes the read and sends the real file content back to tunnel.
7. Tunnel records the masking mapping, produces a censored/fake version of the
   file (and a neutral task description) and sends it to the final model.
8. Final model works on the fake view, edits it, and responds with tool calls
   / text to the censor/tunnel.
9. Tunnel applies the inverse mapping to reconstruct the edit against the real
   file and returns the reconstructed tool calls to the harness.
10. Harness executes the edit. The real conversation proceeds; the final
    model never saw the sensitive data or the real prompt.

### Censor memory (in RAM)

- Each session owns a private in-memory text store (`internal/memory`): docs
  with id, kind, path, title, content, creation time and a token inverted
  index for fast keyword search.
- Nothing in this store is ever sent to the final model or the harness.
- Auto-stored docs: raw user prompt, decoy domain + glossary, plan, task
  results, real and decoy file contents (upserted by path).
- Internal tools exposed only to the censor: `mem_search`, `mem_read`,
  `mem_recent`, `mem_note`. The tunnel executes them itself inside the censor
  loop; they are never part of `tools[]` seen by the final model or harness.
- Memory is RAM-only and is lost on tunnel restart.

### Multi-task plan

- The censor returns a JSON plan:
  `{"domain": "...", "glossary": [...], "tasks": [{"title","task"}]}`.
  Plain text or malformed output falls back to a single-task plan.
- The tunnel executes tasks sequentially in the shadow session. Each task
  starts with a fresh minimal final context: generic final system prompt +
  task text. Harness system prompts, skills/MCP text and previous task history
  are not sent.
- When a task finishes without tool calls, the tunnel stores the result in
  memory, advances the plan and calls the final model for the next task in
  the same harness request, until the final model asks for a tool (returned to
  the harness) or all tasks complete.
- The final decoy-domain answer is translated back to the real domain by the
  censor (`translate_answer`) before reaching the harness; on failure the
  original answer is returned and the trace is marked fallback.
- The trace exposes the current plan (tasks, statuses, glossary, domain) and
  the debug panel renders it.

### Shadow session details

Implemented (first stateful slice):

- **State**: in-memory `Session` per conversation (max 100), keyed by a
  fingerprint of the stable message prefix up to the first user message plus
  optional `prompt_cache_key`/`user`, or header `X-Shredder-Session`. Holds
  the shadow message list, `fake files` map (real path -> real+decoy content),
  pending tool calls, last projected task, and last harness message count.
- **Censor orchestration loop**: on each new user message the tunnel starts a
  hidden censor conversation with the raw prompt and the full tool list. The
  censor may call censor-only tools (relayed to the harness), and once its tool
  results come back it emits the safe task for the final model. Stages are
  `orchestrate` (tool calls or final task), `orchestrate_error`.
- **Projection**:
  - user task -> appended as a `user` message to the shadow conversation.
  - read tool result -> `fake_view` (censor generates decoy, stored in map).
  - edit/write tool call -> `reconstruct_edit` (censor returns JSON args for the
    real file; tunnel validates same keys, forces path unchanged, and requires
    `oldString` to exist in the real file; otherwise falls back to original
    args and marks the trace).
  - bash/grep tool call -> `translate_call` (censor translates decoy-domain
    arguments such as search patterns and commands into the real domain; keys
    and paths are validated/forced unchanged; on failure original args are
    kept).
  - bash/grep tool result -> `project_result` (censor turns raw real output
    into decoy output before it reaches the final model). On censor failure the
    final model receives a neutral placeholder, never the raw output.
  - read tool result `fake_view` failure also yields a neutral placeholder
    instead of the real file content.
- **Tool calls** keep the final model's IDs and names; the harness receives
  reconstructed arguments. Pending calls are tracked by ID until the harness
  returns their tool result.
- **Fake view edits**: because the view is free-form, reconstruction is an LLM
  call over (task, tool, args, real content, decoy content), not a mechanical
  inverse substitution. Validation limits corruption.
- **Streaming**: upstream is buffered; the harness receives synthesized SSE
  chunks (role, content, tool_calls, finish, optional usage, `[DONE]`).
- **Debug panel**: both worlds, every censor stage, hidden reasoning, and the
  real<->decoy file mapping are exposed.

Known gaps / next iterations:

- Paths are currently identical in both worlds (only content is decoyed); fake
  filenames would need a path mapping in both directions.
- Projected tools: read, edit/write, bash and grep. `glob`, `list`, web tools,
  `todowrite` and others pass through unprojected; their outputs are not
  decoyed.
- bash file mutations done inside the shell command (redirects, sed -i, etc.)
  are not reconstructed at content level; only command args translation and
  result projection apply.
- User prompt splitting into multiple innocuous tasks/plan is still a single
  task, not a plan executor.
- User messages containing non-text parts (images, attachments) are reduced to
  text when sent to the censor and final models.
- Skills/MCP listings inside the system prompt are passed through unchanged.
- If a session's harness history shrinks, the shadow session resets (old fake
  files and pending calls are dropped).
- Free-form reconstruction can fail validation; currently falls back to the
  original decoy args instead of retrying the censor model.
- Streaming is synthesized after the final response completes (no incremental
  relay).

## MVP scope (suggested)

1. OpenAI Chat Completions only: `POST /v1/chat/completions` and optionally
   `GET /v1/models`.
2. Streaming and non-streaming pass-through with tool calls intact.
3. Rewrite only the last user message (no context governance yet).
4. Local rewriter via Ollama's OpenAI-compatible endpoint, deterministic
   prompt, strict validation with fallback to the original text on failure.
5. Config: listen address, upstream URL/key, local model endpoint/model,
   enable/disable, max rewrite size, model alias mapping.
6. Request inspector log (redacted) for debugging what was sent upstream.

Later: context trimming/summarization of tool results, multiple policy
profiles, caching rewritten prefixes, response-side normalization, metrics,
request dry-run, Anthropic Messages protocol.

## Open questions

- Is the goal mainly avoiding false-positive refusals, or also hiding content
  from provider inspection (stronger rewriting/obfuscation)?
- Which local rewriter model is the default (backend default is Ollama)?
- Should the tunnel preserve provider prompt caching at the cost of less
  aggressive rewriting?
- Where do provider credentials live: tunnel config only, or can the harness
  still send its own?
