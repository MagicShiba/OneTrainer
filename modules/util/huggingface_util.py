import contextlib
import os
from collections.abc import Callable
from urllib.parse import urlparse

import huggingface_hub
from huggingface_hub import constants as hf_constants


def split_hub_path(value: str) -> tuple[str, str] | None:
    """Split a Hub reference into ``(repo_id, filename)``.

    Accepted forms, matching what the path fields in the UI let through:

    * ``org/repo`` -- a whole repository; ``filename`` is then ``""``
    * ``org/repo/path/file.safetensors`` -- one file inside it
    * ``https://huggingface.co/org/repo[/resolve/<rev>/file]``, ``blob`` too

    Returns ``None`` for anything else, so a local path is left to the caller.
    """
    trimmed = value.strip().rstrip("/")
    if not trimmed:
        return None

    if trimmed.startswith(("http://", "https://")):
        parsed = urlparse(trimmed)
        if parsed.netloc not in {"huggingface.co", "www.huggingface.co", "huggingface.com"}:
            return None
        parts = parsed.path.strip("/").split("/")
        if len(parts) < 2:
            return None
        # drop the resolve/blob/tree marker and its revision: neither is part of the download reference
        rest = parts[2:]
        if rest and rest[0] in {"resolve", "blob"}:
            rest = rest[2:]
        elif rest and rest[0] == "tree":
            rest = rest[2:]
        return "/".join(parts[:2]), "/".join(rest)

    parts = trimmed.split("/")
    if len(parts) < 2 or ":" in parts[0]:
        # a Windows drive ("E:/models/...") is a path, not a repository
        return None
    if trimmed.startswith(("/", "\\", "~")):
        # absolute and home-relative paths are local files
        return None
    return "/".join(parts[:2]), "/".join(parts[2:])


def configure_hub(
        token: str = "",
        offline_mode: bool = False,
        cache_dir: str = "",
        on_status: Callable[[str], None] | None = None,
):
    # hf_xet's adaptive controller ramps download concurrency to 64, and the connection pool follows, saturating
    # a consumer link. A fixed value stops the ramp.
    os.environ.setdefault("HF_XET_FIXED_DOWNLOAD_CONCURRENCY", "8")

    # huggingface_hub reads HF_HUB_OFFLINE and HF_HUB_CACHE from the environment into module constants at import
    # time, and every downstream call reads those constants at call time. transformers and diffusers don't expose
    # a parameter on the internal requests they make (e.g. transformers queries model_info() while loading a
    # large-vocab tokenizer), so overriding the constants here is the only lever that reaches those calls and
    # redirects every HF request for the rest of the process.
    hf_constants.HF_HUB_OFFLINE = offline_mode
    if cache_dir:
        hf_constants.HF_HUB_CACHE = cache_dir

    if not offline_mode and token != "":
        if on_status is not None:
            on_status("logging into Hugging Face")
        with contextlib.suppress(ConnectionError):
            huggingface_hub.login(token=token)
