"""Named OpenAI-compatible endpoints, configured once and used by name.

* :func:`get` - the endpoint called ``name`` (``get("tsubame")``);
* :func:`list_endpoints` - every configured endpoint;
* :class:`Endpoint` - one entry; ``api_key()`` reads its key at call time;
* :func:`config_paths` - the ``config.yaml`` files read (user, then project).

Use one with ``GenAI(endpoint="tsubame")``; its ``api_key_file`` is read again
before every request.

CLI: ``scitex-genai-endpoints list`` / ``scitex-genai-endpoints show NAME``
(never prints a key).
"""

from ._config import config_paths, get, list_endpoints, load_endpoints
from ._endpoint import (
    Endpoint,
    EndpointError,
    EndpointKeyError,
    UnknownEndpointError,
)

__all__ = [
    "Endpoint",
    "EndpointError",
    "EndpointKeyError",
    "UnknownEndpointError",
    "config_paths",
    "get",
    "list_endpoints",
    "load_endpoints",
]

# EOF
