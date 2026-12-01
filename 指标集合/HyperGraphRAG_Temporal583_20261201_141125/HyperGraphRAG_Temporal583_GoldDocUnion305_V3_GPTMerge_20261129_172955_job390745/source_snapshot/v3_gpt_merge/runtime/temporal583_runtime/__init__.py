"""Local data and dense embedding bindings for the frozen official method."""

from .config import InputPaths
from .data import load_build_inputs, load_online_queries

__all__ = ["InputPaths", "load_build_inputs", "load_online_queries"]
