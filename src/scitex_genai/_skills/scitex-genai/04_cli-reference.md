---
description: |
  [TOPIC] CLI Reference
  [DETAILS] List/show named endpoints with scitex-genai-endpoints; test a running model server with scitex-genai-serve selftest; start the authenticated Anthropic-compatible Codex subscription gateway with scitex-genai-gateway or python -m scitex_genai.
tags: [scitex-genai-cli-reference]
---

# CLI Reference

## Endpoints

```bash
scitex-genai-endpoints list [--json] [--config PATH]
scitex-genai-endpoints show NAME [--json] [--config PATH]
```

Lists the named OpenAI-compatible endpoints from `endpoints:` in
`~/.scitex/genai/config.yaml` and `<project>/.scitex/genai/config.yaml`
(project wins per name). Shows where each key is read from, never the key.
An unknown name exits 2 with the configured names. See
[12_endpoints.md](12_endpoints.md).

## Self-test of a model server

```bash
scitex-genai-serve selftest --base http://127.0.0.1:8768/v1 --model NAME \
  --key-file PATH --out selftest.json [--concurrency 4] [--no-tools] [--timeout 600]
```

One chat, one tool call with its round trip, and N chats at once, against any
OpenAI-compatible server. A failed check gets one second try, which the result
shows. Exit code 0: all passed; 1: one failed; 2: wrong call.
`scitex-genai-serve <key>` runs the same test before it announces an engine; the
engine's conf sets it up with `SELFTEST`, `SELFTEST_CONCURRENCY`, `SELFTEST_TOOLS`
and `SELFTEST_TIMEOUT_S`. An engine that fails, or that answers without its key, is
refused with exit code 78, and `scitex-genai-serve launch` does not start it again.

## Gateway

```bash
scitex-genai-gateway \
  --host 127.0.0.1 \
  --port 8765 \
  --log-level info
```

`python -m scitex_genai` accepts the same arguments.

For a deployed inference gateway, drain before restarting:

```bash
scitex-genai-gateway restart-unit --drain-timeout-s 1800
```

`restart-unit` crosses the live gateway's atomic admission barrier before it
invokes systemd. During the bounded wait `/health` returns HTTP 503 with
`status: draining` and `ready: false`. A timeout refuses the restart and leaves
admission closed; explicitly `POST /admin/resume` only after abandoning the
release.

The barrier returns success only after both `in_flight` and `queued` ownership
are zero; the command then restarts the systemd user unit while admission is
still closed.

| Option | Default | Meaning |
| --- | --- | --- |
| `--host` | `127.0.0.1` | HTTP bind address. |
| `--port` | `8765` | HTTP bind port. |
| `--codex-base-url` | `https://chatgpt.com/backend-api` | Codex-compatible upstream base URL. |
| `--log-level` | `info` | Uvicorn log level. |
| `--request-log` | `every` | `summary`: one line a minute with counts; faults are still written at once. |

The command requires `SCITEX_GENAI_GATEWAY_API_KEY`. Account locations come
from `~/.scitex/agent-container/accounts/openai/*/auth.json` when that store
exists. The path-separated `SCITEX_GENAI_CODEX_HOMES` variable is an explicit
override. Without a provider store or override, discovery uses `CODEX_HOME`
and then `~/.codex`.

See [06_http-api.md](06_http-api.md) for Claude Code configuration, endpoint
coverage, account rotation, and security boundaries.
