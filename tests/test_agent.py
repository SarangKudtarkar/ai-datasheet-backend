"""Agent tests with a scripted stand-in for the LLM, so they need no key or network."""
import json

import pytest
from fastapi.testclient import TestClient

from app import rag
from app.agent import build_agent
from app.main import app


def scripted(name, args):
    """First asks for one tool call, then echoes the tool result."""
    def llm(messages):
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": messages[-1]["content"]}
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
    return llm


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def use(client, llm):
    client.app.state.agent = build_agent(client.app.state.predictor, llm)


def ask(client, **extra):
    return client.post("/v1/chat", json={"message": "question", **extra}).json()


def test_numbers_come_from_models(client):
    use(client, scripted("predict", {"Vdd": 1.8, "temperature": 30, "wd": 4}))
    r = ask(client)
    assert r["status"] == "answered" and r["trace"][0].startswith("predict(")
    assert json.loads(r["answer"])["outputs"]["DC_Gain"] == pytest.approx(80.72, abs=0.01)


def test_sweep_returns_plot(client):
    use(client, scripted("sweep", {"variable": "wd", "output": "UGB"}))
    assert len(ask(client)["plot"]["points"]) == 25


@pytest.mark.parametrize("approved", [True, False])
def test_out_of_range_waits_for_approval(client, approved):
    use(client, scripted("predict", {"Vdd": 2.5}))
    r = ask(client)
    assert r["status"] == "needs_approval" and "Vdd=2.5" in r["answer"]
    body = {"thread_id": r["thread_id"], "approved": approved}
    done = client.post("/v1/chat/approve", json=body).json()
    result = json.loads(done["answer"])
    assert result.get("extrapolation") is True if approved else "declined" in result["error"]
    assert client.post("/v1/chat/approve", json=body).status_code == 409


@pytest.mark.parametrize("name,args", [("delete_all", {}), ("predict", {"corner": "zz"}),
                                       ("sweep", {"variable": "wd", "output": "Magic"})])
def test_bad_tool_calls_are_reported(client, name, args):
    use(client, scripted(name, args))
    assert "error" in json.loads(ask(client)["answer"])


def test_loop_is_stopped(client):
    loop = scripted("search_notes", {"query": "gain"})
    use(client, lambda messages: loop(messages[:2]))  # always asks for another tool call
    assert "too many tool calls" in ask(client)["answer"]


def test_llm_failure_is_readable(client):
    def broken(messages):
        raise RuntimeError("quota")
    use(client, broken)
    assert client.post("/v1/chat", json={"message": "hi"}).status_code == 503


def test_notes_search():
    assert "Phase margin" in rag.search("what is phase margin")[0]["source"]
    assert rag.search("zzzz") == []
