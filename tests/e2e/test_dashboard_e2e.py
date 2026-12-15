"""Browser end-to-end test of the dashboard: real server, real LettuceDetect, Playwright Chromium.
The LLM upstream is the TEST DOUBLE in fake_openai_server.py (deterministic, so the run is reproducible).
Opt-in: CHOKE_E2E=1 (needs playwright + chromium and the LettuceDetect weights)."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("CHOKE_E2E") != "1", reason="set CHOKE_E2E=1 to run the browser test")
ROOT = Path(__file__).resolve().parents[2]


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(url, timeout=240, ok=lambda r: r.status_code == 200):
    t = time.time()
    while time.time() - t < timeout:
        try:
            r = httpx.get(url, timeout=2)
            if ok(r):
                return r
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError(url)


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    fp, cp = _port(), _port()
    env = {**os.environ, "OLLAMA_BASE_URL": f"http://127.0.0.1:{fp}/v1", "OLLAMA_MODEL": "fake-model",
           "CHOKE_PORT": str(cp), "CHOKE_DB": str(tmp_path_factory.mktemp("db") / "e2e.sqlite")}
    procs = [subprocess.Popen([sys.executable, "-m", "uvicorn", "tests.e2e.fake_openai_server:app", "--port", str(fp)],
                              cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
             subprocess.Popen([sys.executable, "-m", "choke.server"], cwd=ROOT, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
    base = f"http://127.0.0.1:{cp}"
    _wait(base + "/api/health", ok=lambda r: r.json()["verifiers"]["lettucedetect"]["state"] == "ready"
          and any(p["name"] == "ollama" and p["status"] == "ok" for p in r.json()["providers"]))
    yield base
    for p in procs:
        p.terminate()


def test_dashboard_runs_a_live_comparison(servers):
    from playwright.sync_api import expect, sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_page(viewport={"width": 1280, "height": 900})
        page.goto(servers)
        expect(page.locator("#dot")).to_have_class("dot ok", timeout=30_000)
        expect(page.locator("#loader")).to_have_count(0, timeout=10_000)           # loader leaves once ready
        page.click("#toggleSettings")
        page.select_option("#prov", "ollama")
        page.click(".pill[data-id=q01-arithmetic]")
        expect(page.locator("#q")).to_have_value("How many stations does the Harlow Valley rail line have today?")
        page.click("#run")
        expect(page.locator("#cStatus")).to_have_text("Verified, then shipped.", timeout=120_000)
        expect(page.locator("#bStatus")).to_have_text("Shipped, unchecked.")
        expect(page.locator("#bText")).to_contain_text("25 stations")            # baseline: first answer unchanged
        expect(page.locator("#bText mark.hi")).to_have_count(1)                   # real detector flags it
        expect(page.locator("#cText")).to_contain_text("12 stations")             # CHOKE: restarted answer
        expect(page.locator("#track .att.no")).to_have_count(1)
        expect(page.locator("#track .att.ok")).to_have_count(1)
        page.locator(".judge[data-arm=baseline] button[data-l=incorrect]").click()
        page.locator(".judge[data-arm=choke] button[data-l=correct]").click()
        page.click("#histBtn")
        expect(page.locator("#hist")).to_contain_text("Verified, then shipped.")
        page.click("#closeDrawer")
        page.locator("#evidence").scroll_into_view_if_needed()
        expect(page.locator("#evHead")).to_contain_text("fewer", timeout=10_000)
        page.fill("#q", "")
        page.click("#run")
        expect(page.locator("#formErr")).to_contain_text("question is required")
        b.close()
    runs = httpx.get(servers + "/api/runs").json()
    assert (runs[0]["label_baseline"], runs[0]["label_choke"]) == ("incorrect", "correct")
