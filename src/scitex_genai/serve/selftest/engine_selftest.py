#!/usr/bin/env python3
"""Self-test an OpenAI-compatible model server: does it answer, call tools, and serve several requests at once?

``/health`` says that the server's process is up. It does not say that a reply has text in it, that a tool call
arrives as a tool call, or that requests in parallel survive. Three checks do, with made-up inputs:

- chat: one plain question; the reply must hold the right answer.
- tool_call: a question that needs a tool; the reply must be a proper tool call. The tool's result, a number made up
  for this run, goes back, and the final answer must use it.
- concurrency: N chats at once; every one must be answered.

A model may give one unlucky answer, so a failed check is run a second time, at once. Passed then is passed, but the
result says so and keeps the first reason. There is no second try where luck plays no part: after a request that
ran out of time, a connection that could not be made, or an HTTP 4xx.

Exit code 0 only if every check that was asked for passed, 1 if one failed, 2 for a wrong call. With --no-tools the
tool check is reported as "not tested", never as passed. The same holds for the checks left out after a failed chat.

This file uses the standard library only and imports nothing from scitex-genai, so it can be copied alone to a
machine without the package:

    python3 engine_selftest.py --base http://127.0.0.1:8000/v1 --model NAME --key-file PATH --out selftest.json

The key is read from a file. It is in no output, whatever the server sends back, and it goes to the server named in
--base only: proxy settings are not used and redirects are not followed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import random
import re
import socket
import sys
import threading
import time
from urllib.parse import urlsplit

PASSED = "passed"
FAILED = "failed"
NOT_TESTED = "not tested"
CHECKS = ("chat", "tool_call", "concurrency")
#: How often a check may run until it passes, and what the tries are called.
TRIES = 2
NTH = ("first", "second", "third")

CONCURRENCY = 4
MAX_CONCURRENCY = 64
TIMEOUT_S = 600.0
MAX_TOKENS = 4096
#: What a tool-calling client typically allows for one reply. A model whose reasoning uses this up before it emits
#: the call must fail here, not at the client.
TOOL_MAX_TOKENS = 2048
TOOL_TEMPERATURE = 0.3
MAX_REPLY_BYTES = 16 * 1024 * 1024

TOOL_NAME = "get_weather"
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Return the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Tokyo"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}


class SelftestError(Exception):
    """The server did not do what was asked; the message says what, and never holds the key."""

    def __init__(self, message: str, *, try_again: bool = True) -> None:
        super().__init__(message)
        self.try_again = try_again


class Endpoint:
    """One server, one model, one key, and the time a request may take from start to end."""

    def __init__(
        self, base: str, key: str, model: str, timeout_s: float = TIMEOUT_S
    ) -> None:
        parts = urlsplit(base)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("the base URL must look like http://HOST:PORT/v1")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("the base URL may hold only scheme, host, port and path")
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise ValueError("the key must be one token of printable ASCII")
        if not 0 < timeout_s <= threading.TIMEOUT_MAX:
            raise ValueError(f"the timeout must be positive, got {timeout_s}")
        self.host = parts.hostname
        self.port = parts.port
        self.tls = parts.scheme == "https"
        self.path = parts.path.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout_s = timeout_s
        self._key = key

    def _without_key(self, text: str) -> str:
        """A server may repeat the key in an error; it goes no further than here."""
        for form in (self._key, json.dumps(self._key)[1:-1]):
            text = text.replace(form, "<redacted>")
        return text

    def _exchange(self, body: bytes) -> tuple[int, str]:
        """One POST. A socket timeout starts again with every byte, so a timer ends the request as a whole."""
        kind = http.client.HTTPSConnection if self.tls else http.client.HTTPConnection
        connection = kind(self.host, self.port, timeout=self.timeout_s)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._key}",
        }
        late = threading.Event()
        timer = None
        started = time.monotonic()
        try:
            connection.connect()
            left = max(0.0, self.timeout_s - (time.monotonic() - started))
            timer = threading.Timer(left, _cut, (connection.sock, late))
            timer.daemon = True
            timer.start()
            connection.request("POST", self.path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read(MAX_REPLY_BYTES + 1)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            if late.is_set() or isinstance(exc, socket.timeout):
                raise self._too_late() from None
            # Only the kind of error: its text may hold what the server or the request said.
            kind_of_error = getattr(exc, "strerror", None) or type(exc).__name__
            raise SelftestError(
                f"no usable answer: {kind_of_error}",
                try_again=timer is not None,  # None: there was no connection at all
            ) from None
        finally:
            if timer is not None:
                timer.cancel()
            connection.close()
        if late.is_set():
            raise self._too_late()
        if len(raw) > MAX_REPLY_BYTES:
            raise SelftestError(f"the answer is larger than {MAX_REPLY_BYTES} bytes")
        return response.status, self._without_key(raw.decode("utf-8", "replace"))

    def _too_late(self) -> SelftestError:
        return SelftestError(
            f"no complete answer within {self.timeout_s:g} s", try_again=False
        )

    def chat(self, **request) -> dict:
        """The first choice of one completion, reduced to what the checks need."""
        started = time.monotonic()
        body = json.dumps({"model": self.model, **request}).encode()
        status, text = self._exchange(body)
        if status != 200:
            said = " ".join(text.split())[:300]
            raise SelftestError(
                f"HTTP {status}: {said or 'no text'}",
                try_again=not 400 <= status < 500,
            )
        try:
            answer = json.loads(text)
            choice = answer["choices"][0]
            message = choice["message"]
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            return {
                "content": (message.get("content") or "").strip(),
                "tool_calls": message.get("tool_calls") or [],
                "facts": {
                    "seconds": round(time.monotonic() - started, 3),
                    "finish_reason": choice.get("finish_reason"),
                    "completion_tokens": (answer.get("usage") or {}).get(
                        "completion_tokens"
                    ),
                    "reasoning_chars": len(reasoning or ""),
                },
            }
        except (ValueError, LookupError, TypeError, AttributeError):
            raise SelftestError("the answer is not a chat completion") from None


def _cut(sock: socket.socket, late: threading.Event) -> None:
    late.set()
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # already closed


def _verdict(reason: str, facts: dict, *, try_again: bool = True) -> dict:
    """``reason`` is empty when the check passed; ``try_again`` counts only when it failed."""
    result = {"ok": not reason, "status": FAILED if reason else PASSED}
    if reason:
        result["reason"] = reason
        result["try_again"] = try_again
    return {**result, **facts}


def _not_tested(reason: str) -> dict:
    """``ok`` is neither true nor false: nobody may read this as a pass."""
    return {"ok": None, "status": NOT_TESTED, "reason": reason}


def _with_tries(check, *args) -> dict:
    """The result of the last try, with the failed ones before it under ``earlier``."""
    earlier: list[dict] = []
    while True:
        result = check(*args)
        if result["ok"] or not result["try_again"] or len(earlier) + 1 >= TRIES:
            return {**result, "earlier": earlier} if earlier else result
        earlier.append(result)


def _empty(reply: dict) -> str:
    facts = reply["facts"]
    return (
        f"the reply has no text (finish_reason {facts['finish_reason']}, "
        f"{facts['reasoning_chars']} characters of reasoning)"
    )


def _holds(text: str, *forms: str) -> bool:
    """One of ``forms`` stands in ``text``, and not as a part of a longer number."""
    return any(
        re.search(rf"(?<!\d)(?<!\d\.){re.escape(form)}(?!\.?\d)", text, re.IGNORECASE)
        for form in forms
    )


def _ask(
    endpoint: Endpoint, prompt: str, max_tokens: int, expected: tuple[str, ...] = ()
) -> dict:
    try:
        reply = endpoint.chat(
            temperature=0,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
    except SelftestError as exc:
        return _verdict(str(exc), {}, try_again=exc.try_again)
    content = reply["content"]
    reason = ""
    if not content:
        reason = _empty(reply)
    elif expected and not _holds(content, *expected):
        reason = f"the reply does not hold the right answer ({expected[0]})"
    return _verdict(reason, {**reply["facts"], "content_head": content[:120]})


def check_chat(endpoint: Endpoint, max_tokens: int = MAX_TOKENS) -> dict:
    """One plain question with one right answer."""
    prompt = "Reply with one short sentence: what is 2 + 3?"
    return _ask(endpoint, prompt, max_tokens, ("5", "five"))


def check_concurrency(endpoint: Endpoint, n: int, max_tokens: int = MAX_TOKENS) -> dict:
    """``n`` chats at once. One that fails does not hide what became of the others."""
    prompts = [
        f"In two sentences, explain what a hash table is. (request {i + 1})"
        for i in range(n)
    ]
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        requests = list(pool.map(lambda p: _ask(endpoint, p, max_tokens), prompts))
    bad = [
        f"request {i + 1}: {request['reason']}"
        for i, request in enumerate(requests)
        if not request["ok"]
    ]
    facts = {
        "n": n,
        "seconds": round(time.monotonic() - started, 3),
        "requests": requests,
    }
    return _verdict(
        f"{len(bad)} of {n} requests failed; {bad[0]}" if bad else "",
        facts,
        try_again=all(r["ok"] or r["try_again"] for r in requests),
    )


def _wrong_with_call(reply: dict) -> tuple[str, object]:
    """What is wrong with the first tool call ("" if a client can run it), and its arguments."""
    calls, content = reply["tool_calls"], reply["content"]
    if not calls and TOOL_NAME in content:
        return (
            "the tool call came back as text, not as a tool call: the server's tool-call "
            "parser is missing or does not fit the model"
        ), None
    if not calls:
        return "no tool call" + ("" if content else f": {_empty(reply)}"), None
    try:
        function = calls[0]["function"]
        name, arguments = function["name"], json.loads(function["arguments"])
    except (ValueError, LookupError, TypeError):
        return "the tool call is not valid: its arguments must be a JSON string", None
    if name != TOOL_NAME:
        return f"the reply calls a tool that was not offered: {str(name)[:60]}", None
    if not isinstance(arguments, dict) or "city" not in arguments:
        return "the tool call lacks the required argument 'city'", arguments
    return "", arguments


def check_tool_call(
    endpoint: Endpoint,
    max_tokens: int = TOOL_MAX_TOKENS,
    temperature: float = TOOL_TEMPERATURE,
) -> dict:
    """A tool call and its round trip, in the shape a tool-calling client sends."""
    shape = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "tools": [WEATHER_TOOL],
        "tool_choice": "auto",
    }
    question = "What is the weather in Tokyo right now? Use the tool."
    user = {"role": "user", "content": question}
    try:
        reply = endpoint.chat(messages=[user], **shape)
    except SelftestError as exc:
        return _verdict(str(exc), {}, try_again=exc.try_again)
    calls = reply["tool_calls"]
    reason, arguments = _wrong_with_call(reply)
    facts = {
        **reply["facts"],
        "n_tool_calls": len(calls),
        "arguments": arguments,
        "content_head": reply["content"][:160],
    }
    if reason:
        return _verdict(reason, facts)

    # Made up for this run: an answer that holds it was written by a model that read the result.
    degrees = random.randint(11, 39)
    result = {
        "city": "Tokyo",
        "temperature_celsius": degrees,
        "condition": "light rain",
    }
    messages = [
        user,
        {"role": "assistant", "content": reply["content"], "tool_calls": calls},
        {
            "role": "tool",
            "tool_call_id": calls[0].get("id"),
            "content": json.dumps(result),
        },
    ]
    try:
        final = endpoint.chat(messages=messages, **shape)
    except SelftestError as exc:
        return _verdict(
            f"after the tool's result: {exc}", facts, try_again=exc.try_again
        )
    facts["round_trip"] = {
        **final["facts"],
        "expected": degrees,
        "content_head": final["content"][:160],
    }
    if not final["content"]:
        reason = f"after the tool's result: {_empty(final)}"
    elif not _holds(final["content"], str(degrees), f"{degrees}.0"):
        reason = f"the answer does not use the tool's result ({degrees} degrees)"
    return _verdict(reason, facts)


def run_selftest(
    base: str,
    key: str,
    model: str,
    *,
    concurrency: int = CONCURRENCY,
    tools: bool = True,
    timeout_s: float = TIMEOUT_S,
    max_tokens: int = MAX_TOKENS,
    tool_max_tokens: int = TOOL_MAX_TOKENS,
) -> dict:
    """The whole test as one report: ``ok``, and one entry for each of ``CHECKS``."""
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(
            f"concurrency must be within 1..{MAX_CONCURRENCY}, got {concurrency}"
        )
    endpoint = Endpoint(base, key, model, timeout_s)
    report = {"chat": _with_tries(check_chat, endpoint, max_tokens)}
    if report["chat"]["ok"]:
        report["tool_call"] = (
            _with_tries(check_tool_call, endpoint, tool_max_tokens)
            if tools
            else _not_tested("switched off")
        )
        report["concurrency"] = _with_tries(
            check_concurrency, endpoint, concurrency, max_tokens
        )
    else:
        # A server that hangs would otherwise cost the whole time limit once per check.
        for name in CHECKS[1:]:
            report[name] = _not_tested("the plain chat failed")
    # What was not tested does not decide; after a failed chat, the chat does.
    ok = not any(report[name]["ok"] is False for name in CHECKS)
    return {"ok": ok, "model": model, **report}


def summary(report: dict) -> str:
    """One line for a log: every check with its state, why it failed, and whether it needed another try."""
    parts = []
    for name in CHECKS:
        check = report[name]
        said = f"{name} {check['status']}"
        reasons = [failed["reason"] for failed in check.get("earlier", ())]
        if reasons and check["ok"]:
            said += f" at the {NTH[len(reasons)]} try"
        elif reasons:
            reasons.append(check["reason"])
            said += f" {len(reasons)} times"
        elif check.get("reason"):
            said += f" ({check['reason']})"
        parts.append("; ".join([said, *map("{}: {}".format, NTH, reasons)]))
    return "; ".join(parts)


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base", required=True, help="base URL, e.g. http://127.0.0.1:8000/v1"
    )
    parser.add_argument("--model", required=True, help="the name the server serves")
    parser.add_argument("--key-file", required=True, help="file that holds the key")
    parser.add_argument(
        "--out", required=True, help="write the full report here (JSON)"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=CONCURRENCY,
        help=f"chats at once, 1..{MAX_CONCURRENCY} (default: %(default)s)",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help='for a server without tool support: report the tool check as "not tested"',
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=TIMEOUT_S,
        metavar="SECONDS",
        help="limit for one request, from start to end (default: %(default)g)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_TOKENS,
        help="reply budget of a plain chat (default: %(default)s)",
    )
    parser.add_argument(
        "--tool-max-tokens",
        type=int,
        default=TOOL_MAX_TOKENS,
        help="reply budget of a tool call (default: %(default)s)",
    )
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    parser = build_parser(prog)
    args = parser.parse_args(argv)
    try:
        with open(args.key_file, encoding="utf-8") as handle:
            key = handle.read().strip()
    except (OSError, UnicodeDecodeError) as exc:
        parser.error(f"cannot read --key-file {args.key_file} ({type(exc).__name__})")
    try:
        # Opened first: a path that cannot be written shows now, not after the test.
        with open(args.out, "w", encoding="utf-8") as handle:
            report = run_selftest(
                args.base,
                key,
                args.model,
                concurrency=args.concurrency,
                tools=not args.no_tools,
                timeout_s=args.timeout,
                max_tokens=args.max_tokens,
                tool_max_tokens=args.tool_max_tokens,
            )
            json.dump(report, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    except OSError as exc:
        parser.error(f"cannot write --out {args.out} ({type(exc).__name__})")
    except ValueError as exc:
        parser.error(str(exc))
    verdict = PASSED if report["ok"] else FAILED
    sys.stdout.write(f"self-test {verdict}: {summary(report)}\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
