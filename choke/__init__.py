"""choke: a trust layer for any generate-and-verify loop (RAG, reasoning, agents)."""
from .guard import Attempt, Guard, Result

__all__ = ["Guard", "Result", "Attempt"]
