"""Score retrieval: how often the expected section is ranked first or in the top three.

Run from the repo root:  python -m eval.retrieval_eval
"""
import json
from pathlib import Path

from app import rag


def evaluate(search, k: int = 3) -> tuple[dict, list]:
    cases = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
    hit1 = hit3 = rr = 0.0
    misses = []
    for case in cases:
        titles = [r["source"].split(": ", 1)[1] for r in search(case["q"], k)]
        rank = next((i for i, t in enumerate(titles, 1) if t in case["expect"]), None)
        if rank:
            hit1 += rank == 1
            hit3 += 1
            rr += 1 / rank
        else:
            misses.append((case["q"], titles))
    n = len(cases)
    return {"questions": n, "hit@1": hit1 / n, "hit@3": hit3 / n, "MRR": rr / n}, misses


if __name__ == "__main__":
    scores, misses = evaluate(rag.search)
    print("BM25:", {k: round(v, 2) for k, v in scores.items()})
    for question, got in misses:
        print(f"  missed: {question}  ->  {got}")
