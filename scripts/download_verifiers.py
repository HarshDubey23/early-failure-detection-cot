"""Pre-download the verifier weights into the Hugging Face cache so the demo runs offline afterwards.

    python scripts/download_verifiers.py               # LettuceDetect (required, ~600 MB)
    python scripts/download_verifiers.py --minicheck   # + MiniCheck-RoBERTa-Large (optional, ~1.4 GB)
    python scripts/download_verifiers.py --check       # verify both load with HF_HUB_OFFLINE=1 semantics

Then set HF_HUB_OFFLINE=1 to forbid any network access by transformers.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from choke.verifiers import LETTUCE_ID, MINICHECK_ID  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minicheck", action="store_true")
    ap.add_argument("--check", action="store_true", help="only check the cache (no download)")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    ids = [LETTUCE_ID] + ([MINICHECK_ID] if a.minicheck else [])
    for mid in ids:
        path = snapshot_download(mid, local_files_only=a.check)
        print(f"ok  {mid}  ->  {path}")


if __name__ == "__main__":
    main()
