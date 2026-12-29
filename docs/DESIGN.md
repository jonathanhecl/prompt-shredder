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

## Request lifecycle and debug panel

Current MVP flow per harness request:

1. Harness sends the request to the tunnel (it only ever talks to the tunnel).
2. Tunnel calls the censor (intermediate) model with the last user message and
   gets back a rewritten version. The censor's `reasoning_content` /
   `reasoning` / `reasoning_text` (if any) is captured for debugging and never
   forwarded to the harness.
3. Tunnel sends the rebuilt request (rewritten user text, original tools,
   final.model) to the final model and streams its response back to the
   harness.
4. The whole exchange is recorded in memory (last 200 requests) and exposed on
   the tunnel's own web panel: `http://<listen>/`.

The panel shows, per request: the raw harness request, the original vs
rewritten user text, the censor request/response and hidden thinking, the
final request/response, and the response delivered to the harness. API:
`GET /api/traces`, `GET /api/traces/{id}`, `DELETE /api/traces`.

Next iteration (hidden censor orchestration): let the censor model also
post-process or validate the final response, or run an internal multi-step
loop with the final model, before returning a single harness-shaped response
(content or tool_calls). Streaming and tool deltas must stay intact.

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
