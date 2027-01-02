# Changelog

All notable changes to `scitex-genai` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.9] - 2027-01-02

### Added

- `check_context()` and the gateway's `POST /v1/context/check` check whether a
  prompt fits while reserving tokens for the answer. They report the prompt
  count and context limit when available, and return both in the error when
  the budget is exceeded. An unknown limit or count yields an unknown result.

## [0.4.8] - 2026-12-31

### Fixed

- The gateway warns at startup when `SCITEX_LOGGING_LEVEL=WARNING` suppresses
  `--request-log summary` output. Set `SCITEX_LOGGING_LEVEL=INFO` to see the summaries.
- `--request-log summary`: refusals of the gateway's own look at an engine's `/metrics` are
  counted as `probe_errors`, no longer as `http_errors`. With an engine that has no such page
  every answered request looked like a failed one (#151).

## [0.4.7] - 2026-12-25

### Added

- `scitex-genai-gateway --request-log summary`: one line a minute with counts (sent,
  complete, not complete, HTTP errors, slowest answer) instead of several lines for every
  request, which wear an SSD on a busy gateway. Faults, reroutes, pool changes and the
  first of each refusal are still written at once. The default stays `every`.

## [0.4.6] - 2026-12-24

### Fixed

- A caller that hangs up right after the last event of its answer (`data: [DONE]`,
  `message_stop`, `response.completed`) counts as completed at an inference gateway. It
  was recorded as `client_disconnected` although it had the whole answer, and its
  conversation did not count as a continuation.
- One missed check no longer closes an engine that works. Any failed check that was not a
  timeout, such as a single 503, closed it at once and failed the requests it was
  answering. Now two misses in a row are needed, and the gateway repeats a missed check by
  itself. A refused connection, and an engine that never passed a check, still close at
  once, and `/health` then answers 503 if no other engine is left. Such a member is no
  longer reported as `ready`, so a rollout does not accept it. A good check of any kind
  clears the earlier misses.
- The hold of questions for a member in maintenance (quiesced) is now limited; it had no
  end. If another member can take them, queued and held questions go there five seconds
  after the start of the maintenance, or at once when the engine is away. If none can,
  they wait up to 170 seconds from the start of the maintenance, which a planned change of
  the engine fits into, and then get a 503 `upstream_maintenance` with `Retry-After`.
- The 503 for a member that is reloading now carries the `Retry-After` header it was
  meant to have.

## [0.4.5] - 2026-12-24

### Fixed

- A gateway stopped with `--graceful-rollout-shutdown` lets go of connections that callers
  keep open. A caller that went on asking could stay with the old gateway, and an idle
  connection was closed without notice, which could hit the next question. The old
  gateway now answers for ten more seconds and tells each caller to connect again. This
  needs uvicorn 0.57 (Python 3.11); with an older one the gateway stops as before and
  says so in its log.

## [0.4.4] - 2026-12-24

### Fixed

- A caller that hangs up no longer blocks its conversation at an inference gateway. Many
  clients close the connection as soon as they read `data: [DONE]`. The gateway then kept
  the place of the request, and every further question of the same conversation waited
  without end. The answer is now always closed when its connection ends.
- When a caller stops in the middle of an answer, the gateway closes the connection to an
  engine that takes no abort request (vLLM) at once, so that the engine stops. It read the
  whole answer to its end before, and the conversation waited for that.

## [0.4.3] - 2026-12-24

### Added

- `gateway.admin_routes: false` leaves `/admin/*` out of an inference gateway. One key
  opens the model and these routes, so a service that only asks questions could also
  drain the gateway. The default stays `true`.

### Fixed

- An engine comes back into an inference gateway by itself after a failed connection.
  Before, it stayed out until somebody called `/health`, however long it had been back:
  a gateway with one engine refused every request, one with several quietly lost their
  capacity. Each blocked engine is now asked alone, after 30 seconds (one second if it
  is the only one) and then with growing pauses. A gateway to an outside provider, which
  not even `/health` opened again, tries the next request after the pause.
- A key with a non-ASCII character is refused with 401. It gave 500.
- A call of `/health` no longer cuts off the requests an engine is answering because the
  engine took more than one second for the test. An engine that is late gets five
  seconds before it counts as away. A refused connection still takes it out at once.
- `/openapi.json`, the list of all routes, is no longer served without a key.
- Unknown names under `gateway` in the settings file are named in a warning, and
  `restart-unit` says why it cannot drain when the admin routes are left out.

### Changed

- The tests no longer write a start file into site-packages. Child processes are
  measured through coverage's own setting (coverage 7.10 or newer).

## [0.4.2] - 2026-12-24

### Changed

- The inference gateway makes its HTTP clients once, when it starts, instead of two or
  more for every request, and reads no CA certificates for `http://` engines. Before,
  each request held up the event loop for that, and the first request after a start also
  waited for the loading of the client. Redirects, proxies and time limits are as
  before, no idle connection is kept, and no key or cookie goes from one engine to
  another. Proxy settings, and for `https://` engines the CA certificates, are now read
  at the start; after a change, restart the gateway.

### Fixed

- The inference gateway works on Python 3.10 again, which the package promises. Model
  lists and the other read-only addresses failed there, and a request whose waiting time
  ran out got an internal error instead of its answer.
- A client that left while the gateway asked the engine for its metrics could leave
  "Task exception was never retrieved" in the log, and an old observation for the next
  request.

## [0.4.1] - 2026-12-23

Version 0.4.0 was tagged but not published; everything below is new since 0.3.0.

### Changed (breaking)

- `scitex_genai.serve` announces an engine only after it has answered correctly. Until
  now an engine whose `/health` answered got its tunnel, also when its replies were
  empty or its tool calls came back as text. Now a self-test runs first: a chat, a tool
  call with its round trip, and 4 chats at once. A check that fails is tried once more,
  and the log says so. An engine that fails is stopped, the reason stands in its log,
  and `scitex-genai-serve` ends with exit code 78. What to do before the next start of
  an engine:
  - an engine that is not meant to call tools (for example vLLM without a
    `--tool-call-parser`): add `SELFTEST_TOOLS=0` to its conf. The log then says that
    tools were not tested;
  - to announce an engine without any test, as before: `SELFTEST=0`.

  The tunnel opens later by the time the engine needs for the test's 7 short requests.
- `scitex-genai-serve <key>` ends with exit code 78, no longer 1, when it refused an
  engine: it failed its self-test, or it or its sidecar answers without its key.
- `scitex-genai-serve launch` does not start a refused engine again. Until now it did so
  every 30 seconds. The other engines go on; when none is left, the job ends with exit
  code 1. To bring a refused engine back, correct its conf and launch it again. After
  any other exit an engine is started again, as before.

### Fixed

- The job of `scitex-genai-serve launch` ended as soon as the lease had resubmitted it
  before the walltime; now its engines go on until the walltime.
- An engine that crashes while it is checked is started again, not refused.

### Added

- Conf settings `SELFTEST` (default 1), `SELFTEST_CONCURRENCY` (4), `SELFTEST_TOOLS` (1)
  and `SELFTEST_TIMEOUT_S` (600, for one request).
- `scitex-genai-serve selftest --base URL --model NAME --key-file PATH --out JSON` runs
  the same test against any running OpenAI-compatible server. The file behind it,
  `serve/selftest/engine_selftest.py`, needs only Python's standard library and can be
  copied alone to a machine without this package.

## [0.3.0] - 2026-12-23

### Changed (breaking)

- `scitex_genai.serve` starts an engine only with a key, and every request to the
  engine needs it; only `GET /health` stays open. What to do, in this order:
  1. make a key file (`docs/sphinx/serving.md` has the command);
  2. if a gateway sends requests to the engine, name the file in its entry of
     `gateway.inference_upstreams`: `api_key_file: ~/.scitex/genai/<key>.key`;
  3. add `API_KEY_FILE=~/.scitex/genai/<key>.key` to the engine's conf.

  Without that line `scitex-genai-serve` stops at the start and prints these steps.
  Clients that call an engine's port directly send `Authorization: Bearer <key>`.
- The LiteLLM sidecar of `scitex_genai.serve` follows the same rules. Its key comes
  from a file: set `serve.litellm_master_key_file`, remove `serve.litellm_master_key`
  and `SCITEX_SERVE_LITELLM_MASTER_KEY` (both are refused, with these steps), and give
  its clients the new key.
- The sidecar listens on the new setting `serve.litellm_host`, default `127.0.0.1`. A
  tunnel or client that reaches the sidecar through another host (for example a login
  node) needs it set to an address that host can reach; with the default it stops
  working.
- `scitex_genai.serve` refuses vLLM settings that write what users ask, or what the
  model answers, into the engine's log, unless the conf has `ALLOW_CONTENT_IN_LOG=1`.

### Added

- `scitex_genai.serve` asks a new engine a few routes without its key before the tunnel
  opens, and stops the engine if one of them answers. The tunnel now closes when the
  engine exits and opens again after the next check. Engines write no core dumps.
- `scitex_genai.serve` asks the sidecar without a key after each of its starts, and
  ends the run if it answers. The log files of engine, sidecar and tunnel are
  readable by their owner only.

## [0.2.5] - 2026-12-23

### Added

- Gateway: an entry of `gateway.inference_upstreams` can name an `api_key_file`.
  The gateway sends that key to that engine instead of the caller's credentials,
  in every request it makes to it, its own health and metrics probes included.
  The file is read for each request. Entries without it behave as before.

## [0.2.4] - 2026-12-17

0.2.2 and 0.2.3 were prepared but never published to PyPI; 0.2.4 is the
first release after 0.2.1 and also carries the 0.2.2 changes below.

**Behaviour change:** images are no longer shrunk to a 512-px JPEG. The
original image is sent at full size with its real MIME type (see Fixed), so
image requests can use more input tokens and bytes than before. Resize images
yourself before passing them if you relied on the old cap.

### Added

- `scitex_genai.endpoints`: named OpenAI-compatible endpoints configured
  under `endpoints:` in `~/.scitex/genai/config.yaml` and the project's
  `.scitex/genai/config.yaml` (project wins per name; Python arguments win
  over both). Each entry gives `base_url`, `model`, an optional `label` and
  `context_tokens`, and `api_key_file` or `api_key_env`. `api_key_file` is
  read again before every request, so a key file rewritten in place is used
  by the next request. `GenAI(endpoint="tsubame")` uses one;
  `endpoints.get(name)` raises `UnknownEndpointError` listing the configured
  names. CLI: `scitex-genai-endpoints list` / `show NAME` (never prints a key).
- `GenAI(...).complete(prompt, images=...)`: a non-streaming request that
  returns a `Completion` with `.text` and `.usage` (`input_tokens`,
  `output_tokens`, `total_tokens`) and raises on failure. `last_usage` holds
  the most recent request's tokens on every handler.
- `scitex_genai.conversation`: a conversation that continues across a model
  switch and a fallback. `history_budget` (tokens per destination),
  `fit_history` (newest turns that fit), `switch_note` (one system line for a
  newly chosen model), `Conversation` (all three, recording only answered
  turns) and the `scitex-genai-conversation` CLI (`fit`, `budget`). Moved
  from the SciTeX Hub assistant pane (scitex-hub#1635), which now calls it.

### Fixed

- Image parts keep their real MIME type. PNG/JPEG/WebP/GIF input is sent
  unchanged and labelled with the type its bytes carry (or the
  `{"data": ..., "mime_type": ...}` the caller states). Before, every image was
  re-encoded to a 512-px JPEG, and base64 input of any type was labelled
  `image/jpeg`. Other formats are converted losslessly to PNG.

- The gateway key now resolves from the environment, then `$HOME/.env`,
  then `$SCITEX_DIR/genai/secrets`. Before scitex-config 0.4.0, every
  `get_scitex_dir()` call copied `~/.env` into `os.environ`, so the
  "environment" layer silently carried the key that fleet hosts keep in
  `~/.env`. scitex-config 0.4.0 removed that side effect (scitex-config#47).
  Without an explicit layer, clients would have found no key, and
  `serve`/`install-unit` would have minted a replacement and rotated the key
  every client holds. Only `SCITEX_GENAI_GATEWAY_API_KEY` is read, nothing is
  exported, and a set-but-blank variable still blocks the file, as before.
  `install-unit` persists a `.env`-sourced key into the secrets file. Works
  with scitex-config 0.3.x and 0.4.x.

### Changed

- `serve` and `install-unit` no longer mint a gateway key on their own when
  none resolves. They exit with an error naming the places they looked.
  Minting now needs an explicit `--create-key` (on `install-unit`, only for a
  first install). A host that lost track of its key should fail loudly, not
  rotate the key every client holds.

### Added

- Gateway generations can now roll behind a stable systemd socket proxy: a
  candidate is verified on its private Unix socket and through the public
  frontend before the old process gracefully drains admitted and queued work.
  Health exposes build, installed-code fingerprint, process incarnation and
  frontend generation; retained units support atomic rollback, and bounded
  hashed sticky/QoS metadata is shared across generations.

### Changed

- Local gateway upstreams now use one structured
  `gateway.inference_upstreams` schema with a non-secret label, URL, and
  measured token capacity per member. Placement rejects incapable members and
  balances feasible new sessions by normalized token pressure. Bare URL lists,
  `HOIST_UPSTREAM`, `--inference-upstream`, and the uniform global token-capacity
  setting are retired; deployment migration is documented in the gateway guide.

### Fixed

- Each supervised engine step now requests exactly one node and one GPU, so
  multi-engine leases work when Slurm distributes their GPUs across nodes.
- Gateway drained restarts now cross one admission-locked, server-side empty
  barrier before systemd cutover. Draining health is non-ready, and a bounded
  timeout leaves admission closed with exact remaining ownership counts.

## [0.2.2] - 2026-10-04

### Added

- Typed one-call Systemone decisions with explicit provider, model, account
  label, choices, HOLD outcome and request/response limits. The existing text
  and streaming APIs remain unchanged.

### Fixed

- Decision responses that echo the request credential are withheld, while
  accepted responses retain the original payload and reported model metadata.
- Gateway tests now wait for the admitted upstream request before exercising
  the existing failure fence, preserving the fast-failure and cleanup checks.

## [0.2.0] - 2026-09-05

### Added

- Gateway: relay of Anthropic `/v1/messages` to a pool of local inference
  upstreams (vLLM / LiteLLM) with sticky per-conversation selection and
  health-aware reselection around a dead member (`--inference-upstream`,
  `HOIST_UPSTREAM`). Replaces the hand-run hoist proxy.
- Gateway: settings from `~/.scitex/genai/config.yaml` through scitex-config
  (direct -> file -> environment -> default), and
  `scitex-genai-gateway install-unit`, which writes, reloads and enables the
  systemd user unit from the package (login-shell ExecStart so the profile
  supplies `SCITEX_GENAI_GATEWAY_API_KEY`).
- Serve surface for local model engines (`scitex_genai.serve`): engine confs
  from `~/.scitex/genai/models.d/<key>.conf` (bash-style, `${NAME:-default}`
  expanded), site settings from the `serve:` section, a pure launch renderer
  (engine env with a per-engine node-local cache, vLLM argv, generated LiteLLM
  sidecar config, un-multiplexed reverse tunnel), progress-bounded readiness
  (no fixed timeout while the JIT cache is still growing), a supervising
  runner, the node-side `scitex-genai-serve <key>` console script, and the
  fleet-side `scitex-genai-serve launch` that renders a lease hold body and
  books a persistent scitex-hpc lease with it (`[serve]` extra).

### Changed

- The gateway's upstream pool is backend-neutral (`StickyPool`), shared by the
  Codex-account and inference-upstream backends.
- `scitex-config` and, for the `serve` extra, `scitex-hpc` are declared
  dependencies.

## [0.1.4] - 2026-07-19

### Added

- Provider-qualified Codex account discovery from the SAC account store at
  `~/.scitex/agent-container/accounts/openai/*/auth.json`.

### Changed

- New Codex sessions always pass through quota-aware, least-loaded random
  account selection, including a one-account candidate pool.
- A present but empty or invalid provider account store now fails gateway
  startup loudly instead of silently skipping credentials or changing source.

## [0.1.3] - 2026-07-19

### Fixed

- Claude Code streamed requests now preserve full internal session stickiness
  while satisfying Codex's 64-character cache-key and session-header limits.
- Streamed Codex HTTP errors now surface their actual upstream status and
  message instead of raising `httpx.ResponseNotRead` and leaving the harness
  retrying an opaque broken stream.

## [0.1.2] - 2026-07-19

### Added

- Opt-in LiteLLM dispatch backend for unified provider and self-hosted model
  routing.
- Authenticated Anthropic Messages gateway that keeps Claude Code as the agent
  harness while using Codex subscription accounts as the model backend.
- Multi-account Codex OAuth refresh, quota-aware scheduling, sticky sessions,
  concurrent load spreading, and 401/429/5xx failover.
- Streaming text, image, and tool-call translation between Anthropic Messages
  and Codex Responses protocols.

- Modality-organised package layout: `llm` (implemented), `agent`, `image`,
  `audio`, `video`, `embed`, `multimodal` (reserved namespaces).
- `llm/`: provider factory (`GenAI`) over OpenAI, Anthropic, Google, Groq,
  DeepSeek, Perplexity, Llama. Lifted from `scitex-ai/_gen_ai`.
- Optional extras: `[agent]` (claude-agent-sdk), `[litellm]`, `[ollama]`.
- Smoke tests covering top-level import, lazy `GenAI`, modality submodule
  import, and the reserved-stub `NotImplementedError` contract.
