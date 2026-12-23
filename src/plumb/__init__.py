"""plumb: a Lighthouse-style auditor for ML projects."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("plumb")  # from pyproject.toml, the only place it is written
except PackageNotFoundError:  # run from the source without installing it
    __version__ = "unknown"
