"""Lightweight SAFE package facade for inference.

The installed ``safe`` package imports training, visualization, and experiment
modules from its package initializer. Those modules pin old Transformers APIs
that are not needed to load a tokenizer or decode SAFE strings. This facade
extends the package path to the installed distribution and imports only the
inference-safe modules.
"""

from __future__ import annotations

import sys
import urllib.request
from contextlib import nullcontext
from pathlib import Path

_package_dir = Path(__file__).resolve().parent
for _entry in sys.path:
    _candidate = Path(_entry or ".").resolve() / "safe"
    if _candidate == _package_dir or not (_candidate / "converter.py").is_file():
        continue
    if str(_candidate) not in __path__:
        __path__.append(str(_candidate))
    break
else:
    raise ImportError("cannot locate the installed SAFE package")

# SAFE 0.1.x imports a few helper names that newer Transformers moved or
# removed. Only the tokenizer/converter path is exercised during inference.
import transformers.utils as _transformers_utils

if not hasattr(_transformers_utils, "download_url"):

    def _download_url(url, *args, **kwargs):
        del args, kwargs
        return urllib.request.urlretrieve(url)[0]

    _transformers_utils.download_url = _download_url
if not hasattr(_transformers_utils, "is_offline_mode"):
    _transformers_utils.is_offline_mode = lambda: True
if not hasattr(_transformers_utils, "is_remote_url"):
    _transformers_utils.is_remote_url = lambda value: str(value).startswith(
        ("http://", "https://")
    )
if not hasattr(_transformers_utils, "working_or_temp_dir"):
    _transformers_utils.working_or_temp_dir = nullcontext

from ._exception import (
    SAFEDecodeError,
    SAFEEncodeError,
    SAFEFragmentationError,
)
from .converter import SAFEConverter, decode, encode
from .tokenizer import SAFETokenizer, split

__all__ = [
    "SAFEConverter",
    "SAFEDecodeError",
    "SAFEEncodeError",
    "SAFEFragmentationError",
    "SAFETokenizer",
    "decode",
    "encode",
    "split",
]
