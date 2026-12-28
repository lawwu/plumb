"""Importing this package registers every audit in REGISTRY."""

from plumb.audits import checks, fit_checks, pipeline_checks, practices  # noqa: F401
from plumb.audits.base import REGISTRY

__all__ = ["REGISTRY"]
