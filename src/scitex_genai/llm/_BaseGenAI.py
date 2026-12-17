#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Timestamp: "2025-05-03 11:55:54 (ywatanabe)"
# File: /home/ywatanabe/proj/scitex_repo/src/scitex/ai/_gen_ai/_BaseGenAI.py
# ----------------------------------------
import os

__FILE__ = "./src/scitex/ai/_gen_ai/_BaseGenAI.py"
__DIR__ = os.path.dirname(__FILE__)
# ----------------------------------------

import sys
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Generator, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
from scitex_io import load
import scitex_logging as slogging

from ._calc_cost import calc_cost
from ._completion import Completion, Usage
from ._format_output_func import format_output_func
from ._images import encode_image
from ._PARAMS import MODELS

log = slogging.getLogger(__name__)


class BaseGenAI(ABC):
    def __init__(
        self,
        system_setting: str = "",
        model: str = "",
        api_key: str = "",
        stream: bool = False,
        seed: Optional[int] = None,
        n_keep: int = 1,
        temperature: float = 1.0,
        provider: str = "",
        chat_history: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 4_096,
        base_url: Optional[str] = None,
        api_key_source: Optional[Callable[[], str]] = None,
    ) -> None:
        self.provider = provider
        # When set, the key is read again before every request (a key file
        # rewritten in place, e.g. a named endpoint's ``api_key_file``).
        self._api_key_source = api_key_source
        #: Tokens the most recent request used.
        self.last_usage = Usage()
        self.system_setting = system_setting
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.stream = stream
        self.seed = seed
        self.n_keep = n_keep
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.input_tokens = 0
        self.output_tokens = 0
        self._error_messages: List[str] = []

        self.reset(system_setting)
        self.history = chat_history if chat_history else []

        try:
            self.verify_model()
            self.client = self._init_client()
        except Exception as error:
            log.error(error)
            self._error_messages.append(f"\nError:\n{str(error)}")

    @classmethod
    def list_models(cls, provider: Optional[str] = None) -> List[str]:
        """List available models for the provider. If provider is None, list all models."""
        if provider:
            indi = [
                provider.lower() in api_key_env.lower()
                for api_key_env in MODELS["api_key_env"]
            ]
            models = MODELS[indi].name.tolist()
            providers = MODELS[indi].provider.tolist()

        else:
            indi = np.arange(len(MODELS))
            models = MODELS.name.tolist()
            providers = MODELS.provider.tolist()

        for provider, model in zip(providers, models):
            log.info(f"- {provider} - {model}")

        return models

    def gen_error(
        self, return_stream: bool
    ) -> tuple[bool, Optional[Union[str, Generator]]]:
        error_exists = bool(self._error_messages)
        if not error_exists:
            return False, None

        error_msgs = self._error_messages
        self._error_messages = []

        if not self.stream:
            return True, "".join(error_msgs)

        stream_obj = self._to_stream(error_msgs)
        return True, (
            self._yield_stream(stream_obj) if not return_stream else stream_obj
        )

    def __call__(
        self,
        prompt: Optional[str] = None,
        prompt_file: Optional[str] = None,
        images: List[Any] = None,
        format_output: bool = False,
        return_stream: bool = False,
    ) -> Union[str, Generator]:
        # ----------------------------------------
        # Handles Prompt and Prompt File
        if (not prompt) and (not prompt_file):
            log.warning("Please input prompt\n")
            return

        if prompt_file:
            file_content = load(prompt_file)
            # Escape special characters
            escaped_content = [repr(line)[1:-1] for line in file_content]
            prompt = (
                str(prompt).strip() + "\n\n" + str("\n".join(escaped_content)).strip()
            )

        # if prompt_file:
        #     prompt = (
        #         str(prompt).strip()
        #         + "\n\n"
        #         + str("\n".join(load(prompt_file))).strip()
        #     )

        if prompt.strip() == "":
            log.warning("Please input prompt\n")
            return
        # ----------------------------------------

        self.update_history("user", prompt or "", images=images)

        error_flag, error_obj = self.gen_error(return_stream)
        if error_flag:
            return error_obj

        try:
            if not self.stream:
                return self._call_static(format_output)

            if return_stream:
                self.stream, orig_stream = return_stream, self.stream
                stream_obj = self._call_stream(format_output)
                self.stream = orig_stream
                return stream_obj

            return self._yield_stream(self._call_stream(format_output))

        except Exception as error:
            self._error_messages.append(f"\nError:\n{str(error)}")
            error_flag, error_obj = self.gen_error(return_stream)
            if error_flag:
                return error_obj

    def _yield_stream(self, stream_obj: Generator) -> str:
        accumulated = []
        for chunk in stream_obj:
            if chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()
                accumulated.append(chunk)
        result = "".join(accumulated)
        self.update_history("assistant", result)
        return result

    def _call_static(self, format_output: bool = True) -> str:
        out_text = self._api_call_static_with_usage()
        out_text = format_output_func(out_text) if format_output else out_text
        self.update_history("assistant", out_text)
        return out_text

    def _api_call_static_with_usage(self) -> str:
        before = (self.input_tokens, self.output_tokens)
        out_text = self._api_call_static()
        self.last_usage = Usage(
            input_tokens=self.input_tokens - before[0],
            output_tokens=self.output_tokens - before[1],
        )
        return out_text

    def complete(
        self, prompt: str, *, images: Optional[List[Any]] = None
    ) -> Completion:
        """Send one prompt (optionally with images) and wait for the whole answer.

        Unlike calling the instance, this never streams and never returns an
        error as text: a failed request raises, and leaves the history as it
        was before the call.

        Parameters
        ----------
        prompt : str
            The user's text.
        images : list, optional
            Images sent with the prompt: bytes, paths, data URLs, base64, or
            ``{"data": ..., "mime_type": "image/png"}``. PNG/JPEG/WebP/GIF are
            sent unchanged with their real MIME type.

        Returns
        -------
        Completion
            ``.text``, ``.usage`` (``input_tokens``, ``output_tokens``,
            ``total_tokens``) and ``.model``.
        """
        if not prompt or not str(prompt).strip():
            raise ValueError("prompt is empty")
        if self._error_messages:
            errors, self._error_messages = self._error_messages, []
            raise RuntimeError("".join(errors).strip())
        saved_history = list(self.history)
        try:
            self.update_history("user", prompt, images=images)
            out_text = self._api_call_static_with_usage()
        except Exception:
            self.history = saved_history
            raise
        self.update_history("assistant", out_text)
        return Completion(text=out_text, usage=self.last_usage, model=self.model)

    def _current_api_key(self) -> str:
        """The key for the next request: re-read from its source when there is one."""
        if self._api_key_source is not None:
            self.api_key = self._api_key_source() or ""
        return self.api_key

    def _call_stream(self, format_output: Optional[bool] = None) -> Generator:
        return self._api_call_stream()

    @abstractmethod
    def _init_client(self) -> Any:
        """Returns client"""
        pass

    def _api_format_history(self, history):
        """Returns chat_history by handling differences in API expectations"""
        return history

    @abstractmethod
    def _api_call_static(self) -> str:
        """Returns out_text by handling differences in API expectations"""
        pass

    @abstractmethod
    def _api_call_stream(self) -> Generator:
        """Returns stream by handling differences in API expectations"""
        pass

    def _get_available_models(self) -> List[str]:
        indi = [
            self.provider.lower() in api_key_env.lower()
            for api_key_env in MODELS["api_key_env"]
        ]
        return MODELS[indi].name.tolist()

    @property
    def available_models(self) -> List[str]:
        return self._get_available_models()

    def reset(self, system_setting: str = "") -> None:
        self.history = []
        if system_setting:
            self.history.append({"role": "system", "content": system_setting})

    def _ensure_alternative_history(
        self, history: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        if len(history) < 2:
            return history

        if history[-1]["role"] == history[-2]["role"]:
            last_content = history.pop()["content"]
            history[-1]["content"] += f"\n\n{last_content}"
            return self._ensure_alternative_history(history)

        return history

    @staticmethod
    def _ensure_start_from_user(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if history and history[0]["role"] != "user":
            history.pop(0)
        return history

    @staticmethod
    def _ensure_base64_encoding(image):
        """Base64 of one image input, unchanged when PNG/JPEG/WebP/GIF."""
        return encode_image(image)[0]

    @staticmethod
    def _image_part(image) -> Dict[str, str]:
        data, mime_type = encode_image(image)
        return {"type": "_image", "_image": data, "_mime": mime_type}

    def update_history(self, role: str, content: str, images=None) -> None:
        if images is not None:
            content = [
                {"type": "text", "text": content},
                *[self._image_part(image) for image in images],
            ]

        self.history.append({"role": role, "content": content})

        if len(self.history) > self.n_keep:
            self.history = self.history[-self.n_keep :]

        self.history = self._ensure_alternative_history(self.history)
        self.history = self._ensure_start_from_user(self.history)
        self.history = self._api_format_history(self.history)

    def verify_model(self) -> None:
        # Self-hosted / OpenAI-compatible endpoints legitimately serve models
        # that are not in the MODELS table; skip the membership check for them.
        if getattr(self, "base_url", None):
            return
        if self.model not in self.available_models:
            message = (
                f"Specified model {self.model} is not supported for the API Key ({self.masked_api_key}). "
                f"Available models for {str(self)} are as follows:\n{self.available_models}"
            )
            raise ValueError(message)

    @property
    def masked_api_key(self) -> str:
        return f"{self.api_key[:4]}****{self.api_key[-4:]}"

    def _add_masked_api_key(self, text: str) -> str:
        return text + f"\n(API Key: {self.masked_api_key}"

    @property
    def cost(self) -> float:
        return calc_cost(self.model, self.input_tokens, self.output_tokens)

    @staticmethod
    def _to_stream(string: Union[str, List[str]]) -> Generator[str, None, None]:
        """Converts string or list of strings to generator for streaming."""
        chunks = string if isinstance(string, list) else [string]
        for chunk in chunks:
            if chunk:
                yield chunk


def main() -> None:
    pass


if __name__ == "__main__":
    import scitex

    CONFIG, sys.stdout, sys.stderr, plt, CC = scitex.session.start(
        sys, plt, verbose=False
    )
    main()
    scitex.session.close(CONFIG, verbose=False, notify=False)

"""
python src/scitex/ai/_gen_ai/_BaseGenAI.py
python -m src.scitex_ai._gen_ai._BaseGenAI
"""

# EOF
