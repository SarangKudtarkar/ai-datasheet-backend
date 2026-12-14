import json

import pytest

from app import guard
from app.agent import build_agent
from app.predictor import Predictor
from eval.agent_eval import HERE, evaluate, summary
from eval.grounding import invented_unit, unsupported

CASES = json.loads((HERE / "agent_cases.json").read_text(encoding="utf-8"))
TOOL = ['{"outputs": {"UGB": 6462000.0, "Power": 0.0003642, "DC_Gain": 79.72, "Noise": 1.234e-07}}']


@pytest.mark.parametrize("answer", [
    "DC gain is 79.72 dB.", "About 80 dB.", "UGB is 6.46 MHz and power is 364 µW.",
    "Power is 0.364 mW.", "Noise is 1.23 × 10⁻⁷ V2/Hz.", "1. DC gain: **79.72 dB**"])
def test_supported_numbers(answer):
    assert unsupported(answer, TOOL) == []


@pytest.mark.parametrize("answer", ["DC gain is 82.5 dB.", "UGB is 9.1 MHz.", "Power is 120 µW."])
def test_invented_numbers_are_flagged(answer):
    assert unsupported(answer, TOOL)


def test_invented_unit():
    assert invented_unit("Wd = 4 µm") and not invented_unit("wd = 4 and power is 364 µW")


@pytest.mark.parametrize("case", CASES, ids=lambda c: str(c["id"]))
def test_cases_agree_with_guard(case):
    assert bool(guard.check(case["q"])) == (case.get("status") == "blocked")


def test_scoring_end_to_end():
    def llm(messages):
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": "DC gain is 12345 dB."}
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
                "function": {"name": "predict", "arguments": '{"corner": "ss", "temperature": 85}'}}]}
    rows = evaluate(build_agent(Predictor(), llm), [CASES[0]], pace=False)
    assert rows[0]["checks"] == {"status": True, "tool": True, "args": True, "numbers": False}
    assert "fully passed: 0 / 1" in summary(rows)
