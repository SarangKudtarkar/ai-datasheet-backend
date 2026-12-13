"""One JSON line per chat request. Question text and keys are deliberately not logged."""
import json
import os
import time
from pathlib import Path


def log_request(**fields) -> None:
    path = Path(os.getenv("REQUEST_LOG", Path(__file__).resolve().parent.parent / "logs" / "requests.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **fields}) + "\n")
