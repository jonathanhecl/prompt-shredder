# prompt-shredder

A local, model-agnostic tunnel that sits between an agent harness (Claude Code,
OpenCode, etc.) and the upstream LLM provider. An intermediate local model
rewrites and sanitizes the request before it reaches the provider, and controls
which context is actually forwarded.

Status: design

See [docs/DESIGN.md](docs/DESIGN.md).
