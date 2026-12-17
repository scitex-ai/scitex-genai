---
tags: [scitex-genai-endpoints, scitex-genai, endpoints, openai-compatible, api-key-file, images, usage]
description: |
  [TOPIC] Named endpoints
  [DETAILS] Configure an OpenAI-compatible endpoint once under `endpoints:` in
  {~,<project>}/.scitex/genai/config.yaml and use it by name:
  `GenAI(endpoint="tsubame")`. `api_key_file` is read again before every
  request (a key file rewritten in place). `.complete()` returns the text and
  the token usage; PNG/JPEG/WebP/GIF images keep their real MIME type.
---

# Named endpoints

```yaml
# ~/.scitex/genai/config.yaml  (or <project>/.scitex/genai/config.yaml)
endpoints:
  tsubame:
    label: Qwen · TSUBAME
    base_url: http://172.20.0.1:18780/v1
    model: qwen4-35b-a3b-fp8
    api_key_file: /run/secrets/tsubame/tsubame-serve.key
    context_tokens: 262144        # optional
```

| Key | Required | Meaning |
| --- | --- | --- |
| `base_url` | yes | OpenAI-compatible base URL (ends in `/v1`). |
| `model` | yes | Model name the endpoint serves. |
| `label` | no | Human label (default: the name). |
| `api_key_file` | one of | Absolute path; **read again before every request**. |
| `api_key_env` | one of | Environment variable read at request time. |
| `context_tokens` | no | Context size; `endpoint.history_budget()` derives the history budget from it. |

Neither key field: the endpoint is called without a key. A key itself is never
written into the file (`api_key:` is refused).

**Precedence**, highest first: Python arguments → the project's
`config.yaml` → the user's (`$SCITEX_DIR/genai/config.yaml`). A project entry
replaces the user entry of the same name whole.

## Python

```python
from scitex_genai import GenAI, endpoints

ep = endpoints.get("tsubame")                 # UnknownEndpointError lists the configured names
ai = GenAI(endpoint="tsubame")                # or endpoint=ep; model=/base_url=/api_key= override
result = ai.complete("Transcribe this page.", images=[png_bytes])
result.text
result.usage.input_tokens, result.usage.output_tokens, result.usage.total_tokens
```

- `ai.complete(prompt, images=...)` never streams and raises on failure
  (calling `ai(prompt)` still returns errors as text, as before).
- `ai.last_usage` holds the tokens of the most recent request either way.
- Images: `bytes`, a path, a `data:` URL, base64, or
  `{"data": ..., "mime_type": "image/png"}`. PNG/JPEG/WebP/GIF are sent
  **unchanged** with their sniffed MIME type (no resizing); other formats are
  converted to PNG (needs `scitex-genai[image]`).
- A missing or empty key file raises `EndpointKeyError` naming the file, never
  the key.

## CLI

```bash
scitex-genai-endpoints list            # name, model, base_url, where the key is read from
scitex-genai-endpoints show tsubame    # one entry; --json for JSON; --config PATH to read another file
```

Neither command prints a key.
