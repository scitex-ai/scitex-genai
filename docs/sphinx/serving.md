# Serving local models

`scitex-genai` owns model-engine configuration, launch, supervision, and the
single-port inference gateway. Model settings live in
`~/.scitex/genai/models.d/<key>.conf`; start from the tracked
`examples/serve/qwen38-27b-sglang.conf` profiles.

The measured one-H100 512k and 256k production profiles, their distinct
ports, launch commands, and conservative gateway budgets are documented in
`docs/QWEN_TP1_PROFILES.md` in the source tree. They run through the same
supervisor described here; the older TP=1 context-concurrency fixture remains
an isolated benchmark and is not a production launcher.

## Every engine asks for a key

An engine starts only with a key, and every request to it needs that key. The
health check, `GET /health`, stays open. Set it up in this order:

1. Make the key file on the machine that runs the engine. Only its owner may
   read it, and it holds one key of at least 32 characters:

   ```bash
   (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' \
     > ~/.scitex/genai/<key>.key)
   ```

2. If a gateway sends requests to the engine, put the same file on the
   gateway's machine and name it in the engine's entry, **before** the engine
   starts with a key (see "Engines that ask for a key" on the gateway page):

   ```yaml
   gateway:
     inference_upstreams:
       - label: qwen38-27b
         url: http://127.0.0.1:18773
         token_capacity: 1600000
         api_key_file: ~/.scitex/genai/<key>.key
   ```

3. Name the file in the engine's conf:

   ```bash
   API_KEY_FILE=~/.scitex/genai/<key>.key
   ```

Clients that call the engine's own port send `Authorization: Bearer <key>`.

How the key travels: vLLM and the sidecar get it in their environment, SGLang
in a settings file only the owner can read (`<base>/engine-<key>.yaml`). It is
never an argument, because every user of a machine can read command lines, and
`--dry-run` shows only the name of the file. The file is read when the launcher
starts; after a change, start the launcher again.

vLLM's own check covers `/v1/...` only, so the launcher adds a small middleware
that asks on every other route as well, and turns the interactive API pages off.
SGLang's own check is used; its probe routes, `/metrics` among them, stay open.
The way SGLang takes the key was read in its current source; for any other
version, the check after the start decides.

Before the tunnel opens, the launcher asks a few routes without the key. If one
of them answers, it stops the engine and ends with an error, whatever the
version or the options of the engine are.

This happens after every start of the engine. The tunnel is open only while a
checked engine runs: it closes when the engine exits and opens again after the
next check. On the engine's own machine, other users can reach the port during
the seconds between the start of the engine and the end of the check.

## An engine is announced only after it has answered

`/health` says that the engine's process is up. It does not say that a reply has
text in it, or that a tool call arrives as a tool call. So after the check of the
key, and before the tunnel opens and the log says READY, the launcher tests the
engine with made-up requests:

| Check | The engine fails when |
| --- | --- |
| `chat` | the reply to a simple question is empty (for example because reasoning used up the whole reply) or wrong |
| `tool_call` | a question that needs a tool gives no valid tool call, or gives it as text; or the final answer does not use the tool's result, a number made up for this run |
| `concurrency` | one of several chats sent at once is not answered |

A failed check is run a second time, at once, because a model may give one
unlucky answer. If it then passes, the engine is announced, and the log says
`tool_call passed at the second try; first: <reason>`; an engine that needs this
often deserves a look. There is no second try after a request that ran out of
time, a connection that could not be made, or an HTTP 4xx.

Every request has a time limit, counted from its sending to the end of its answer.
Time in the engine's own queue counts too: with `SELFTEST_CONCURRENCY` above
`MAX_NUM_SEQS` some requests wait for others, so the limit must leave room for
that. When the chat fails, the other two checks are not run.

An engine that fails is not announced: the launcher stops the engine, the sidecar
and the tunnel, writes the reason to the engine's log, and ends with exit code 78.
The test runs after every start of the engine, restarts included.

Exit codes of `scitex-genai-serve <key>`:

| Code | Meaning | `scitex-genai-serve launch` |
| --- | --- | --- |
| 78 | the engine was refused: it failed its self-test, or it (or its sidecar) answers without its key | does not start it again, and logs what to do |
| 2 | wrong call, conf or settings | starts it again after 30 seconds |
| other | any other end, for example a crash or an unreadable key file | starts it again after 30 seconds |

An engine whose process ends during the checks has crashed; it is not refused.
The other engines of the same allocation go on when one is refused. When none is
left, the job ends with exit code 1 instead of holding the machine idle. While
another engine keeps the job alive, a refused one gets its next chance when the
lease resubmits the job before the walltime.

The conf of an engine can change the test:

| Setting | Default | Meaning |
| --- | --- | --- |
| `SELFTEST` | `1` | `0`: announce the engine without a test |
| `SELFTEST_CONCURRENCY` | `4` | chats at once, 1 to 64 |
| `SELFTEST_TOOLS` | `1` | `0`: this engine does not call tools. The result says "not tested", never "passed" |
| `SELFTEST_TIMEOUT_S` | `600` | limit for one request, in seconds |

A reply may use up to 4096 tokens in a chat and 2048 in a tool call, but not more
than half of `MAX_MODEL_LEN`.

The same test runs by hand against any OpenAI-compatible server:

```bash
scitex-genai-serve selftest --base http://127.0.0.1:8768/v1 --model my-model \
  --key-file ~/.scitex/genai/my-model.key --out selftest.json
```

It exits with 0 when all checks passed, 1 when one failed and 2 for a wrong call;
`--no-tools` leaves out the tool check. The report holds the start of each reply
and never the key. On a machine without this package, copy the one file
`src/scitex_genai/serve/selftest/engine_selftest.py` there and run it with
`python3` and the same options. It connects directly: proxy settings are not used.

## The sidecar follows the same rules

The LiteLLM sidecar passes requests on with the engine's key, so it has a key of
its own, which its clients send. Set it up once for all engines of a site:

1. Make the key file on the machine that runs the sidecar, with the same
   command as above, for example as `~/.scitex/genai/litellm.key`. The same
   rules hold: readable by its owner only, one key of at least 32 characters.

2. Name it in `~/.scitex/genai/config.yaml`:

   ```yaml
   serve:
     litellm_master_key_file: ~/.scitex/genai/litellm.key
     litellm_host: 127.0.0.1   # the default
   ```

3. Remove `serve.litellm_master_key` from the config and
   `SCITEX_SERVE_LITELLM_MASTER_KEY` from the environment. The launcher refuses
   both, because a key comes only from a file. To name the file in the
   environment, set `SCITEX_SERVE_LITELLM_MASTER_KEY_FILE`.

4. Give the clients of the sidecar the new key.

The sidecar listens on `serve.litellm_host`, by default on its own machine only.
A tunnel or a client that reaches the sidecar through another host, for example
a login node, needs `serve.litellm_host` set to an address that this host can
reach; with the default it stops working.

The generated `<base>/litellm-<key>.yaml` names variables, not keys. The keys go
into the sidecar's environment when it starts.

After every start of the sidecar, restarts included, the launcher asks it for
`/v1/models` and `/v1/chat/completions` without a key. While it does not answer,
nothing waits for it. If it answers with anything but a refusal, the launcher
stops the engine, the sidecar and the tunnel, and ends with an error. A sidecar
that gives only server errors (5xx) for a minute counts as open.

## What stays out of the engine's log

With default settings vLLM logs the parameters of a request, not its text. The
launcher refuses settings that change this: logging of replies, a debug or
trace level, logging of request bodies or raw responses, and speculative
decoding (after a failed step vLLM writes the guessed tokens to its log). To
accept one of them for an engine, add `ALLOW_CONTENT_IN_LOG=1` to its conf.
These rules cover vLLM; SGLang's logging options are not checked.

Engines write no core dumps: a dump would hold prompts and replies. Only the
owner can read the log files of the engine, the sidecar and the tunnel.

## Session-aware SGLang caching

Cache locality has three separate parts:

1. Compiled kernels are stored below
   `serve.cache_root/<engine-key>-cache`, so an engine restart on the same node
   can reuse compilation artifacts.
2. Gateway stickiness sends later requests for an explicit session back to
   the same backend. Stickiness cannot prevent eviction within that backend.
3. SGLang's session-aware `UnifiedRadixCache` associates reusable KV leaves
   with a top-level `session_id`. It evicts unreferenced KV before referenced
   KV when possible.

The launcher enables the third layer with
`SGLANG_ENABLE_UNIFIED_RADIX_TREE=1` and
`--enable-session-radix-cache`. Before starting the engine, it validates that
the pinned image implements both controls and the metrics flag; an older image
is refused instead of silently starting without session retention. The
canonical Qwen profiles enable metrics for cache/eviction observation on the
next controlled server activation.

Each supervised SGLang process start also receives a fresh opaque
`scitex_engine_generation` label through `--extra-metric-labels`. The gateway
consumes that label from the scheduler gauges to prevent cache-report history
from surviving an engine restart. The label is process identity only; it
contains no model, host, job, request, or session data. The name is reserved by
`scitex-genai serve` if a profile supplies other extra labels.

Clients should send a stable `X-SciTeX-Session-ID` header. The compatibility
headers `session_id` and `x-session-id` are also accepted, in that order after
the canonical header. The gateway replaces the raw value with a bounded,
domain-separated SHA-256 key and removes all raw session headers. On the
SGLang OpenAI chat and Responses routes, it adds the opaque key as the
request's top-level `session_id`. If no explicit identity is present,
body-derived affinity may still keep a request on one backend, but it does not
register an SGLang session. Requests of one named session are served one at a time;
requests whose session was only derived from the body never wait for each other.

Session references are **soft protection, not pinned memory**. Referenced KV
may still be evicted when unreferenced KV is insufficient. Each request must
also continue to carry its complete intended prompt; `session_id` does not
reconstruct conversation history. See SGLang's
[session-aware radix cache documentation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/session_radix_cache.mdx).

The pinned SGLang build propagates top-level `session_id` through OpenAI chat
completions and Responses requests. Its native Anthropic Messages request
model currently ignores that extension. `/v1/messages` remains wire-compatible
and backend-sticky, but does not receive intra-backend session protection until
the pinned SGLang Anthropic adapter propagates the field. Prefer the OpenAI
chat or Responses route when session-aware retention is required.

Explicit session closure is not currently sent by the gateway. Consequently,
references remain active for the lifetime of the engine process; they remain
evictable under pressure. A future lifecycle integration should call SGLang's
`/close_session` when the owning agent session ends.

No configuration change restarts a live engine. These settings take effect on
the next normal or controlled server activation.

## Gateway operator status

The inference gateway exposes `GET /admin/status` using the same API-key
authentication as the relay and drain endpoints. The stable JSON document has
`schema_version: 1` and reports current running/queued request and estimated
input-token totals, oldest queue age, and cumulative queue-time, time-to-first-
token, output-token, and cache-tier observations.

`admission.tickets` is an ephemeral snapshot, capped at 256 entries. Each entry
contains only the configured non-secret upstream label, an opaque 12-character
session label, estimated input tokens, queue age, priority/admission class, cache classification,
cold-prefill flag, and bypass count. Raw session IDs, request bodies, prompt text,
headers, and storage-backend names are never included. `tickets_omitted` reports
any entries beyond the cap. The cumulative counters reset when the gateway
process restarts and token/cache totals advance only when the upstream response
actually reports them.

Example:

```console
curl -H 'Authorization: Bearer <gateway-key>' http://127.0.0.1:18772/admin/status
```
