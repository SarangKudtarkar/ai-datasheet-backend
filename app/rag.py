"""Keyword (BM25) search over the markdown notes in knowledge/. No API or vector DB needed."""
import math
import re
from collections import Counter
from pathlib import Path

NOTES_DIR = Path(__file__).resolve().parent.parent / "knowledge"


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def load_chunks() -> list[dict]:
    """Each '## ' section of each note is one chunk. Re-read on every call, so edits apply at once."""
    chunks = []
    for path in sorted(NOTES_DIR.glob("*.md")):
        for part in re.split(r"(?m)^## ", path.read_text(encoding="utf-8"))[1:]:
            chunks.append({"source": f"{path.name}: {part.splitlines()[0].strip()}", "text": part.strip()})
    return chunks


def search(query: str, k: int = 3) -> list[dict]:
    chunks = load_chunks()
    if not chunks:
        return []
    docs = [Counter(_tokens(c["text"])) for c in chunks]
    avg = sum(sum(d.values()) for d in docs) / len(docs)
    scores = [0.0] * len(docs)
    for term in set(_tokens(query)):
        df = sum(term in d for d in docs)
        if not df:
            continue
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            tf = d[term]
            scores[i] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * sum(d.values()) / avg))
    ranked = sorted(zip(scores, range(len(chunks))), reverse=True)
    return [chunks[i] for score, i in ranked[:k] if score > 0]
