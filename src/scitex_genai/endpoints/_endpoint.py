"""One named OpenAI-compatible endpoint: where it is, which model, where its key is."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from ..conversation import history_budget


class EndpointError(ValueError):
    """An endpoint entry that does not validate."""


class UnknownEndpointError(LookupError):
    """A name that no configured endpoint carries."""


class EndpointKeyError(RuntimeError):
    """An endpoint whose key cannot be read (the message never holds the key)."""


@dataclass(frozen=True)
class Endpoint:
    """A named endpoint; holds where its key is, never the key itself.

    ``api_key()`` reads the key at the moment it is called: ``api_key_file`` is
    read again for every request, so a key file rewritten in place (the
    TSUBAME window key) is picked up without restarting anything.
    """

    name: str
    base_url: str
    model: str
    label: str = ""
    api_key_file: str = ""
    api_key_env: str = ""
    #: The model's context size in tokens (0: unknown).
    context_tokens: int = 0
    #: The config file the entry came from ("" when built in Python).
    source: str = ""

    def __post_init__(self) -> None:
        name = str(self.name or "").strip()
        if not name or any(ch.isspace() for ch in name):
            raise EndpointError(f"endpoint name must be one word, got {self.name!r}")
        base_url = str(self.base_url or "").strip().rstrip("/")
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise EndpointError(
                f"endpoint {name!r}: base_url must be an http(s) URL, got {self.base_url!r}"
            )
        model = str(self.model or "").strip()
        if not model:
            raise EndpointError(f"endpoint {name!r}: model is required")
        key_file = str(self.api_key_file or "").strip()
        key_env = str(self.api_key_env or "").strip()
        if key_file and key_env:
            raise EndpointError(
                f"endpoint {name!r}: give api_key_file or api_key_env, not both"
            )
        if key_file:
            key_file = os.path.expanduser(key_file)
            if not os.path.isabs(key_file):
                raise EndpointError(
                    f"endpoint {name!r}: api_key_file must be an absolute path"
                )
        try:
            context_tokens = int(self.context_tokens or 0)
        except (TypeError, ValueError) as exc:
            raise EndpointError(
                f"endpoint {name!r}: context_tokens must be an integer"
            ) from exc
        if context_tokens < 0:
            raise EndpointError(f"endpoint {name!r}: context_tokens must be >= 0")
        label = " ".join(str(self.label or "").split()) or name
        for attr, value in (
            ("name", name),
            ("base_url", base_url),
            ("model", model),
            ("label", label),
            ("api_key_file", key_file),
            ("api_key_env", key_env),
            ("context_tokens", context_tokens),
            ("source", str(self.source or "")),
        ):
            object.__setattr__(self, attr, value)

    @classmethod
    def from_mapping(
        cls, name: str, raw: Mapping[str, Any], *, source: str = ""
    ) -> "Endpoint":
        """Build from one ``endpoints.<name>`` YAML mapping; unknown keys are refused."""
        if not isinstance(raw, Mapping):
            raise EndpointError(f"endpoint {name!r}: entry must be a mapping")
        allowed = {f.name for f in fields(cls)} - {"name", "source"}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            hint = (
                " (write the key into a file and use api_key_file)"
                if ("api_key" in unknown)
                else ""
            )
            raise EndpointError(
                f"endpoint {name!r}: unknown keys {unknown}; allowed: {sorted(allowed)}"
                + hint
            )
        return cls(name=name, source=source, **dict(raw))

    def with_overrides(self, **overrides: Any) -> "Endpoint":
        """A copy with some fields replaced (``None`` values are ignored)."""
        given = {k: v for k, v in overrides.items() if v is not None}
        if "api_key_file" in given:
            given.setdefault("api_key_env", "")
        elif "api_key_env" in given:
            given.setdefault("api_key_file", "")
        return replace(self, **given)

    def api_key(self) -> str:
        """The key, read now: from ``api_key_file`` (every call) or ``api_key_env``.

        Returns ``""`` for an endpoint configured without a key.
        """
        if self.api_key_file:
            path = Path(self.api_key_file)
            try:
                key = path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise EndpointKeyError(
                    f"endpoint {self.name!r}: api_key_file {path} is not readable "
                    f"({exc.strerror or type(exc).__name__})"
                ) from None
            if not key:
                raise EndpointKeyError(
                    f"endpoint {self.name!r}: api_key_file {path} is empty"
                )
            return key
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "").strip()
            if not key:
                raise EndpointKeyError(
                    f"endpoint {self.name!r}: environment variable "
                    f"{self.api_key_env} is not set"
                )
            return key
        return ""

    def history_budget(self, **kwargs: Any) -> int:
        """Tokens of conversation history to send here (``conversation.history_budget``)."""
        return history_budget(context_tokens=self.context_tokens, **kwargs)

    def as_dict(self) -> dict:
        """The entry without its key: safe to print or log."""
        return {
            "name": self.name,
            "label": self.label,
            "base_url": self.base_url,
            "model": self.model,
            "api_key_file": self.api_key_file,
            "api_key_env": self.api_key_env,
            "context_tokens": self.context_tokens,
            "source": self.source,
        }


# EOF
