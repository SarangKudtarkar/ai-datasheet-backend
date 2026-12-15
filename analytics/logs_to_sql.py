"""Loads logs/requests.jsonl into SQLite and prints answers to a few questions (see queries.sql).

Run from the backend folder:  python analytics/logs_to_sql.py
The database is rebuilt on every run. Question text is never logged, so none is stored here.
"""
import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "logs" / "requests.jsonl"
DB = HERE / "requests.db"

SCHEMA = """
CREATE TABLE requests (
    id INTEGER PRIMARY KEY, time TEXT, thread_id TEXT, role TEXT, status TEXT,
    latency_ms INTEGER, llm_calls INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER, error TEXT);
CREATE TABLE request_tools (request_id INTEGER REFERENCES requests(id), tool TEXT);
"""


def load() -> sqlite3.Connection:
    if not LOG.exists():
        sys.exit(f"No log at {LOG}. Ask a few chat questions first.")
    DB.unlink(missing_ok=True)
    db = sqlite3.connect(DB)
    db.executescript(SCHEMA)
    for line in LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cur = db.execute(
            "INSERT INTO requests (time, thread_id, role, status, latency_ms, llm_calls,"
            " prompt_tokens, completion_tokens, error) VALUES (?,?,?,?,?,?,?,?,?)",
            [r.get("time"), r.get("thread_id"), r.get("role"), r.get("status"), r.get("latency_ms"),
             r.get("llm_calls"), r.get("prompt_tokens"), r.get("completion_tokens"), r.get("error")])
        db.executemany("INSERT INTO request_tools VALUES (?,?)",
                       [(cur.lastrowid, t) for t in r.get("tools", [])])
    db.commit()
    return db


def show(db, title: str, sql: str):
    cursor = db.execute(sql)
    names = [d[0] for d in cursor.description]
    rows = cursor.fetchall()
    print(f"\n== {title}")
    widths = [max(len(str(x)) for x in [n] + [r[i] for r in rows]) for i, n in enumerate(names)]
    print("  ".join(n.ljust(w) for n, w in zip(names, widths)))
    for r in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))


if __name__ == "__main__":
    db = load()
    print(f"Loaded {db.execute('SELECT COUNT(*) FROM requests').fetchone()[0]} requests into {DB}")
    queries = (HERE / "queries.sql").read_text(encoding="utf-8")
    for block in queries.split("-- "):
        if block.strip():
            title, _, sql = block.partition("\n")
            show(db, title.strip(), sql)
