#!/usr/bin/env python3
# Timestamp: "2025-01-22 01:21:11 (ywatanabe)"
# File: _OpenAI.py

import scitex_str

THIS_FILE = "/home/ywatanabe/proj/scitex_repo/src/scitex/ai/_gen_ai/_OpenAI.py"


"""Imports"""
import os

from openai import OpenAI as _OpenAI
import scitex_logging as slogging

from ._BaseGenAI import BaseGenAI

log = slogging.getLogger(__name__)

#: Sent when an endpoint needs no key: the client refuses an empty one.
_NO_KEY = "EMPTY"


def image_url_part(item: dict) -> dict:
    """One internal ``_image`` part as an OpenAI ``image_url`` part, real MIME kept."""
    mime_type = item.get("_mime") or "image/jpeg"
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{item['_image']}"},
    }

"""Functions & Classes"""


class OpenAI(BaseGenAI):
    def __init__(
        self,
        system_setting="",
        model="",
        api_key=os.getenv("OPENAI_API_KEY"),
        stream=False,
        seed=None,
        n_keep=1,
        temperature=1.0,
        chat_history=None,
        max_tokens=None,
        base_url=None,
        api_key_source=None,
    ):
        self.passed_model = model
        if api_key_source is not None:
            # Read now so a missing key fails at construction; read again
            # before every request (see BaseGenAI._current_api_key).
            api_key = api_key_source() or _NO_KEY

        # import scitex
        # scitex_str.print_debug()
        # scitex.gen.printc(model)

        if model.startswith("o"):
            for reasoning_effort in ["low", "midium", "high"]:
                model = model.replace(f"-{reasoning_effort}", "")

        # Set max_tokens based on model
        if max_tokens is None:
            if "gpt-4-turbo" in model:
                max_tokens = 128_000
            elif "gpt-4" in model:
                max_tokens = 8_192
            elif "gpt-3.5-turbo-16k" in model:
                max_tokens = 16_384
            elif "gpt-3.5" in model:
                max_tokens = 4_096
            else:
                max_tokens = 4_096

        super().__init__(
            system_setting=system_setting,
            model=model,
            api_key=api_key,
            stream=stream,
            seed=seed,
            n_keep=n_keep,
            temperature=temperature,
            provider="OpenAI",
            chat_history=chat_history,
            max_tokens=max_tokens,
            base_url=base_url,
            api_key_source=api_key_source,
        )

    def _init_client(
        self,
    ):
        client = _OpenAI(api_key=self.api_key, base_url=self.base_url)
        return client

    def _request_client(self):
        """The client for the next request, with the key read again if it has a source."""
        if self._api_key_source is None:
            return self.client
        return self.client.with_options(api_key=self._current_api_key() or _NO_KEY)

    def _api_call_static(self):
        kwargs = dict(
            model=self.passed_model,
            messages=self.history,
            seed=self.seed,
            stream=False,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # # o models adjustment
        # import scitex
        # scitex_str.print_debug()
        # scitex.gen.printc(kwargs.get("model"))

        if kwargs.get("model").startswith("o"):
            kwargs.pop("max_tokens")
            for reasoning_effort in ["low", "midium", "high"]:
                if reasoning_effort in kwargs["model"]:
                    kwargs["reasoning_effort"] = reasoning_effort
                    kwargs["model"] = kwargs["model"].replace(
                        f"-{reasoning_effort}", ""
                    )
        # import scitex
        # scitex_str.print_debug()
        # scitex.gen.printc(kwargs.get("model"))
        # scitex.gen.printc(kwargs.get("reasoning_effort"))
        # scitex_str.print_debug()

        output = self._request_client().chat.completions.create(**kwargs)
        usage = getattr(output, "usage", None)
        if usage is not None:
            self.input_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.output_tokens += getattr(usage, "completion_tokens", 0) or 0

        out_text = output.choices[0].message.content

        return out_text

    def _api_call_stream(self):
        kwargs = dict(
            model=self.model,
            messages=self.history,
            max_tokens=self.max_tokens,
            n=1,
            stream=self.stream,
            seed=self.seed,
            temperature=self.temperature,
            stream_options={"include_usage": True},
        )

        if kwargs.get("model").startswith("o"):
            for reasoning_effort in ["low", "midium", "high"]:
                kwargs["reasoning_effort"] = reasoning_effort
                kwargs["model"] = kwargs["model"].replace(f"-{reasoning_effort}", "")
            full_response = self._api_call_static()
            for char in full_response:
                yield char
            return

        stream = self._request_client().chat.completions.create(**kwargs)
        buffer = ""

        for chunk in stream:
            if chunk:
                try:
                    self.input_tokens += chunk.usage.prompt_tokens
                except:
                    pass
                try:
                    self.output_tokens += chunk.usage.completion_tokens
                except:
                    pass

                try:
                    current_text = chunk.choices[0].delta.content
                    if current_text:
                        buffer += current_text
                        # Yield complete sentences or words
                        if any(char in ".!?\n " for char in current_text):
                            yield buffer
                            buffer = ""
                except Exception:
                    pass

        # Yield any remaining text
        if buffer:
            yield buffer

    def _api_format_history(self, history):
        formatted_history = []
        for msg in history:
            if isinstance(msg["content"], list):
                content = []
                for item in msg["content"]:
                    if item["type"] == "text":
                        content.append({"type": "text", "text": item["text"]})
                    elif item["type"] == "_image":
                        content.append(image_url_part(item))
                    else:
                        # Already in wire form (formatted on an earlier turn).
                        content.append(item)
                formatted_msg = {"role": msg["role"], "content": content}
            else:
                formatted_msg = {
                    "role": msg["role"],
                    "content": msg["content"],
                }
            formatted_history.append(formatted_msg)
        return formatted_history


def main() -> None:
    import scitex

    ai = scitex_ai.GenAI(
        model="o1-low",
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    log.info(ai("hi, could you tell me what is in the pic?"))

    # print(
    #     ai(
    #         "hi, could you tell me what is in the pic?",
    #         images=[
    #             "/home/ywatanabe/Downloads/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
    #         ],
    #     )
    # )
    pass


# def main():
#     model = "o1-mini"
#     # model = "o1-preview"
#     # model = "gpt-4o"
#     stream = True
#     max_tokens = 4906
#     m = scitex_ai.GenAI(model, stream=stream, max_tokens=max_tokens)
#     m("hi")

if __name__ == "__main__":
    import sys

    import matplotlib.pyplot as plt

    import scitex

    CONFIG, sys.stdout, sys.stderr, plt, CC = scitex.session.start(
        sys, plt, verbose=False
    )
    main()
    scitex.session.close(CONFIG, verbose=False, notify=False)

# EOF
"""
python -m scitex_ai._gen_ai._OpenAI
"""

# EOF
