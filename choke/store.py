"""SQLite execution history: every run (successful, failed, cancelled), its full event trace, and human labels."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, created_at TEXT, batch_id TEXT, curated_id TEXT, status TEXT,
  provider TEXT, model TEXT, config TEXT, question TEXT, document TEXT, reference TEXT,
  baseline_status TEXT, baseline_text TEXT, choke_status TEXT, choke_text TEXT, attempts_used INTEGER,
  baseline_tokens INTEGER, choke_tokens INTEGER, baseline_ms INTEGER, choke_ms INTEGER,
  first_score REAL, threshold REAL, error TEXT,
  label_baseline TEXT, label_choke TEXT, label_note TEXT, labeled_at TEXT);
CREATE TABLE IF NOT EXISTS events (run_id TEXT, seq INTEGER, ts TEXT, type TEXT, lane TEXT, payload TEXT,
  PRIMARY KEY (run_id, seq));
CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, created_at TEXT, kind TEXT, status TEXT, config TEXT,
  summary TEXT);
"""
LABELS = ("correct", "incorrect", "unsupported", "non_answer")
CSV_COLS = ("id", "created_at", "batch_id", "curated_id", "status", "provider", "model", "question", "reference",
            "baseline_status", "baseline_text", "choke_status", "choke_text", "attempts_used", "baseline_tokens",
            "choke_tokens", "baseline_ms", "choke_ms", "first_score", "threshold", "error", "label_baseline",
            "label_choke", "label_note")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript(SCHEMA)

    def create_run(self, cfg: dict, question: str, document: str, reference: str, batch_id=None,
                   curated_id=None) -> str:
        rid = uuid.uuid4().hex[:12]
        with self.lock, self.db:
            self.db.execute("INSERT INTO runs (id, created_at, batch_id, curated_id, status, provider, model, config,"
                            " question, document, reference) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (rid, _now(), batch_id, curated_id, "running", cfg["provider"], cfg["model"],
                             json.dumps(cfg), question, document, reference))
        return rid

    def add_event(self, rid: str, e: dict) -> None:
        """Folds each event into the run row as it arrives, so an interrupted run is still recorded."""
        payload = {k: v for k, v in e.items() if k not in ("seq", "ts", "type", "lane")}
        upd = {}
        t = e["type"]
        if t == "baseline_released":
            tk = e["tokens"]
            upd = {"baseline_status": e["status"], "baseline_text": e["text"], "baseline_ms": e["latency_ms"],
                   "baseline_tokens": None if tk["completion"] is None else (tk["prompt"] or 0) + tk["completion"]}
        elif t == "run_started":
            upd = {"threshold": e["threshold"]["threshold"]}
        elif t == "verification_completed" and e.get("attempt") == 1:
            upd = {"first_score": e.get("score")}
        elif t in ("choke_released", "abstained", "choke_failed"):
            tok = None if e["completion_tokens"] is None else (e["prompt_tokens"] or 0) + e["completion_tokens"]
            upd = {"choke_status": e["status"], "choke_text": e.get("text"), "attempts_used": e["attempts_used"],
                   "choke_tokens": tok, "choke_ms": e["wall_ms"], "status": "completed"}
        elif t == "cancelled":
            upd = {"status": "cancelled"}
        elif t == "error":
            upd = {"status": "error", "error": e.get("message")}
        with self.lock, self.db:
            self.db.execute("INSERT INTO events VALUES (?,?,?,?,?,?)",
                            (rid, e["seq"], e["ts"], t, e["lane"], json.dumps(payload)))
            if upd:
                self.db.execute(f"UPDATE runs SET {', '.join(k + '=?' for k in upd)} WHERE id=?",
                                (*upd.values(), rid))

    def finish_if_running(self, rid: str, status: str, error: str | None = None) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE runs SET status=?, error=COALESCE(?, error) WHERE id=? AND status='running'",
                            (status, error, rid))

    def label(self, rid: str, baseline: str | None, choke: str | None, note: str = "") -> bool:
        for v in (baseline, choke):
            if v is not None and v not in LABELS:
                raise ValueError(f"label must be one of {LABELS}")
        with self.lock, self.db:
            cur = self.db.execute("UPDATE runs SET label_baseline=?, label_choke=?, label_note=?, labeled_at=? "
                                  "WHERE id=?", (baseline, choke, note[:500], _now(), rid))
        return cur.rowcount == 1

    def run(self, rid: str) -> dict | None:
        with self.lock:
            r = self.db.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
            ev = self.db.execute("SELECT * FROM events WHERE run_id=? ORDER BY seq", (rid,)).fetchall()
        if not r:
            return None
        d = dict(r)
        d["config"] = json.loads(d["config"])
        d["events"] = [{"seq": e["seq"], "ts": e["ts"], "type": e["type"], "lane": e["lane"],
                        **json.loads(e["payload"])} for e in ev]
        return d

    def runs(self, limit: int = 200, batch_id: str | None = None) -> list:
        q, a = "SELECT * FROM runs", ()
        if batch_id:
            q, a = q + " WHERE batch_id=?", (batch_id,)
        with self.lock:
            rows = self.db.execute(q + " ORDER BY created_at DESC LIMIT ?", (*a, limit)).fetchall()
        return [{k: r[k] for k in CSV_COLS} for r in rows]

    def runs_csv(self, batch_id: str | None = None) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(self.runs(100000, batch_id))
        return buf.getvalue()

    def create_batch(self, kind: str, cfg: dict) -> str:
        bid = uuid.uuid4().hex[:10]
        with self.lock, self.db:
            self.db.execute("INSERT INTO batches VALUES (?,?,?,?,?,?)", (bid, _now(), kind, "running",
                                                                         json.dumps(cfg), None))
        return bid

    def finish_batch(self, bid: str, status: str, summary: dict | None = None) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE batches SET status=?, summary=? WHERE id=?", (status, json.dumps(summary), bid))

    def batches(self) -> list:
        with self.lock:
            rows = self.db.execute("SELECT * FROM batches ORDER BY created_at DESC").fetchall()
        return [{**dict(r), "config": json.loads(r["config"]), "summary": json.loads(r["summary"] or "null")}
                for r in rows]
