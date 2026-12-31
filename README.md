# prompt-shredder

A local, model-agnostic tunnel that sits between an agent harness (OpenCode
first) and the final LLM provider. An intermediate local model (the censor)
rewrites prompts, generates decoy views of tool results, and reconstructs real
tool calls before they reach the harness. The tunnel keeps a shadow session
with the final model so it never sees the real prompt or real files.

Status: stateful OpenAI-compatible MVP with hidden censor orchestration,
censor RAM memory + multi-task plan, read/edit/bash/grep projection, tool
visibility filtering, shadow sessions and debug web panel. Also exposes native
Ollama endpoints (`/api/tags`, `/api/show`, `/api/chat`) for Ollama-style
clients, advertising one model named `<final.model> (shredder)`.

See [docs/DESIGN.md](docs/DESIGN.md).

Tip: set `"censored_topics": ["cryptography", "cybersecurity"]` in `config.json`
to make the censor model pay extra attention to topics the final provider tends
to refuse or censor.

## Disclaimer

This is a proof of concept created for educational purposes. The author is not
responsible for any misuse of this tool.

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
