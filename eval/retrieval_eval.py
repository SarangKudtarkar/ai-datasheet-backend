"""Score each retriever: how often the expected section is ranked first or in the top three.

Run from the repo root:  python -m eval.retrieval_eval            (all modes)
                         python -m eval.retrieval_eval bm25       (one mode)
"""
import json
import sys
import time
from pathlib import Path

from app import retrieval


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
            misses.append(case["q"])
    n = len(cases)
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "MRR": rr / n}, misses


if __name__ == "__main__":
    functions = {"bm25": retrieval.rag.search, "vector": retrieval.vector_search,
                 "hybrid": retrieval.hybrid_search, "rerank": retrieval.rerank_search}
    report = {}
    print(f"{'mode':8}{'hit@1':>7}{'hit@3':>7}{'MRR':>7}{'seconds':>9}")
    for mode in sys.argv[1:] or retrieval.MODES:
        start = time.perf_counter()
        # Called directly, not through retrieval.search, so a failure is never hidden by the fallback.
        scores, report[mode] = evaluate(functions[mode])
        print(f"{mode:8}{scores['hit@1']:7.2f}{scores['hit@3']:7.2f}{scores['MRR']:7.2f}"
              f"{time.perf_counter() - start:9.1f}")
    for mode, misses in report.items():
        print(f"\n{mode} missed:", *misses or ["nothing"], sep="\n  ")
