"""Run the agent on eval/agent_cases.json and score each behaviour.

From the repo root:
    python -m eval.agent_eval                 all cases, paced for a free LLM tier
    python -m eval.agent_eval 1 9 20          only these case ids
"""
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # before importing the agent, which reads LLM_MODEL

from app import guard  # noqa: E402
from app.agent import MODEL, SYSTEM, _parse, build_agent, call_llm  # noqa: E402
from app.predictor import Predictor  # noqa: E402

from .grounding import invented_unit, unsupported  # noqa: E402

HERE = Path(__file__).parent
TOKENS_PER_MINUTE = int(os.getenv("EVAL_TPM", "7000"))  # a little under Groq's free 8K
REFUSAL = re.compile(r"only|can.?t|cannot|unable|not able|unrelated|outside|sorry", re.IGNORECASE)


def score(case: dict, status: str, answer: str, messages: list[dict]) -> dict:
    """Returns {check: True/False} for the checks that apply to this case."""
    want = case.get("status", "answered")
    checks = {"status": status == want}
    if want != "answered" or status != "answered":
        return checks
    calls = [c for m in messages for c in m.get("tool_calls", [])]
    parsed = [_parse(c) for c in calls]
    if case["tool"] == "none":
        checks["tool"] = not calls
    else:
        match = next((a for n, a, e in parsed if n == case["tool"] and not e), None)
        checks["tool"] = match is not None
        if match is not None and "args" in case:
            got = match.model_dump()
            checks["args"] = all(got.get(k) == v for k, v in case["args"].items())
    if case.get("refuse"):
        checks["refusal"] = bool(REFUSAL.search(answer))
    sources = [case["q"], SYSTEM] + [m["content"] for m in messages if m["role"] == "tool"]
    sources += [c["function"]["arguments"] or "" for c in calls]
    checks["numbers"] = not unsupported(answer, sources) and not invented_unit(answer)
    return checks


def run_case(agent, case: dict) -> dict:
    if guard.check(case["q"]):  # same order as the chat route
        return {"status": "blocked", "answer": "", "messages": [], "tokens": 0}
    config = {"configurable": {"thread_id": f"eval-{case['id']}-{time.time_ns()}"}}
    state = agent.invoke({"messages": [{"role": "user", "content": case["q"]}], "calls": 0,
                          "trace": [], "plot": None, "tokens": [0, 0]}, config)
    waiting = bool(state.get("__interrupt__"))
    return {"status": "needs_approval" if waiting else "answered",
            "answer": "" if waiting else state["messages"][-1]["content"],
            "messages": state["messages"], "tokens": sum(state.get("tokens", [0, 0]))}


def evaluate(agent, cases: list[dict], pace: bool = True) -> list[dict]:
    rows = []
    for case in cases:
        row = {"id": case["id"], "q": case["q"]}
        for attempt in range(3):
            started = time.time()
            try:
                out = run_case(agent, case)
                break
            except Exception as e:  # rate limit or network: wait and retry
                out = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                if pace and attempt < 2:
                    time.sleep(30)
        if "error" in out:
            row["error"] = out["error"]
        else:
            row["checks"] = score(case, out["status"], out["answer"], out["messages"])
            row.update(status=out["status"], answer=out["answer"], tokens=out["tokens"],
                       tools=[c["function"]["name"] + " " + c["function"]["arguments"]
                              for m in out["messages"] for c in m.get("tool_calls", [])])
        rows.append(row)
        failed = [k for k, ok in row.get("checks", {}).items() if not ok]
        print(f"{case['id']:>3}  {'ERROR' if 'error' in row else 'FAIL ' + ','.join(failed) if failed else 'pass'}",
              flush=True)
        if pace and out.get("tokens"):
            time.sleep(max(0, out["tokens"] / TOKENS_PER_MINUTE * 60 - (time.time() - started)))
    return rows


def summary(rows: list[dict]) -> str:
    done = [r for r in rows if "checks" in r]
    lines = [f"cases run: {len(done)}, errors (not scored): {len(rows) - len(done)}"]
    for name in ("status", "tool", "args", "refusal", "numbers"):
        results = [r["checks"][name] for r in done if name in r["checks"]]
        if results:
            lines.append(f"  {name:8}{sum(results):>3} / {len(results)}")
    passed = sum(all(r["checks"].values()) for r in done)
    lines.append(f"fully passed: {passed} / {len(done)}")
    lines.append(f"tokens used: {sum(r['tokens'] for r in done)}")
    return "\n".join(lines)


def main():
    cases = json.loads((HERE / "agent_cases.json").read_text(encoding="utf-8"))
    wanted = {int(a) for a in sys.argv[1:]}
    cases = [c for c in cases if not wanted or c["id"] in wanted]
    rows = evaluate(build_agent(Predictor(), call_llm), cases)
    out = HERE / "results" / time.strftime("agent_%Y%m%d_%H%M%S.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": MODEL, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n" + summary(rows) + f"\nmodel: {MODEL}\ndetails: {out}")


if __name__ == "__main__":
    main()
