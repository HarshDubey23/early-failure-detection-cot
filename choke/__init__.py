"""choke: a trust layer for any generate-and-verify loop (RAG, reasoning, agents)."""
import sys
from pathlib import Path

# the live demo reuses the research code in src/ (LettuceDetect, prompts, sentence spans)
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from .guard import Attempt, Guard, Result  # noqa: E402

__all__ = ["Guard", "Result", "Attempt"]
