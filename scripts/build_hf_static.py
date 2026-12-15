"""Build a static Hugging Face Space (sdk: static) of the CHOKE project page into build/hf_static.

The page's GET endpoints are snapshotted to data/*.json from the released artifacts via the real API
(no model calls, no verifier warmup); the live A/B demo is replaced by run-it-locally instructions.
Upload: hf upload <user>/<space> build/hf_static . --repo-type space
"""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "hf_static"
os.environ.setdefault("CHOKE_SKIP_WARMUP", "1")
os.environ.setdefault("CHOKE_PUBLIC", "1")
os.environ.setdefault("CHOKE_DB", str(ROOT / "build" / "static_build.sqlite"))
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import choke.server as server  # noqa: E402

CARD = """---
title: CHOKE · Choke Points and Loop Risk Control
emoji: ⏳
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: true
license: mit
short_description: Where LLM failures are decided; how to control loop risk
datasets:
  - Harsharhs/ChokeBench
tags:
  - hallucination-detection
  - process-supervision
  - risk-control
  - llm-reasoning
---

Project page for three papers on LLM generate–verify–retry loops, with the
[ChokeBench dataset](https://huggingface.co/datasets/Harsharhs/ChokeBench) and the
[code on GitHub](https://github.com/HarshDubey23/early-failure-detection-cot).
All figures are computed in the browser from data snapshotted from the released artifacts.
The live CHOKE system needs a model and verifier server; run it locally with `python -m choke.server`.
"""


def get(c, path):
    r = c.get(path)
    if r.status_code != 200:
        raise SystemExit(f"{path}: HTTP {r.status_code}")
    return r


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "data").mkdir(parents=True)
    (OUT / "papers").mkdir()
    with TestClient(server.app) as c:
        html = (ROOT / "choke" / "web" / "dashboard.html").read_text(encoding="utf-8")
        html = html.replace("<head>", "<head>\n<script>window.CHOKE_STATIC=true</script>", 1)
        (OUT / "index.html").write_text(html, encoding="utf-8")
        cfg = get(c, "/api/config").json()
        for name, path in [("config", "/api/config"), ("evidence", "/api/evidence"), ("chokebench", "/api/chokebench")]:
            (OUT / "data" / f"{name}.json").write_text(json.dumps(get(c, path).json()), encoding="utf-8")
        for det in ("lettucedetect", "minicheck"):
            for b in cfg["budgets"]:
                for cap in (1, 2, 3, 6):
                    r = get(c, f"/api/benchmark/archive?detector={det}&budget={b}&cap={cap}")
                    (OUT / "data" / f"archive_{det}_{b}_{cap}.json").write_text(json.dumps(r.json()), encoding="utf-8")
        for n in server.PAPERS:
            (OUT / "papers" / f"{n}.pdf").write_bytes(get(c, f"/papers/{n}.pdf").content)
            (OUT / "papers" / f"{n}.png").write_bytes(get(c, f"/papers/{n}.png").content)
        (OUT / "teaser.png").write_bytes(get(c, "/teaser.png").content)
    (OUT / "README.md").write_text(CARD, encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"built {OUT.relative_to(ROOT)}: {sum(1 for f in OUT.rglob('*') if f.is_file())} files, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
