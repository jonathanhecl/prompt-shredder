# prompt-shredder

A local, model-agnostic tunnel that sits between an agent harness (OpenCode
first) and the final LLM provider. An intermediate local model rewrites the
last user message before it reaches the provider; structured fields (tools,
tool calls, streaming) pass through untouched.

Status: MVP scaffold working against OpenAI-compatible chat completions.

See [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

```bash
cp config.example.json ~/.config/prompt-shredder/config.json
# edit listen, censor.* and final.*
go run ./cmd/prompt-shredder -config ~/.config/prompt-shredder/config.json
```

Then point OpenCode at `http://127.0.0.1:8787/v1` using the custom provider
recipe in `docs/DESIGN.md`.

Debug panel: open `http://127.0.0.1:8787/` to inspect each request: harness
prompt, censor rewrite and hidden thinking, final request/response, and the
response delivered to the harness.
