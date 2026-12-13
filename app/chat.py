import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from langgraph.types import Command
from pydantic import BaseModel, Field

from . import guard
from .auth import current_role
from .tracing import log_request

router = APIRouter(prefix="/v1/chat")
log = logging.getLogger("uvicorn.error")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    thread_id: str | None = Field(default=None, max_length=64)


class Approval(BaseModel):
    thread_id: str = Field(max_length=64)
    approved: bool


def _run(request: Request, payload, thread_id: str, role: str):
    started = time.perf_counter()
    agent = request.app.state.agent
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state = agent.invoke(payload, config)
    except Exception as e:  # LLM key, quota or network problems
        log.exception("chat failed")
        log_request(thread_id=thread_id, role=role, status="error", error=type(e).__name__,
                    latency_ms=round((time.perf_counter() - started) * 1000))
        raise HTTPException(503, f"The language model call failed ({type(e).__name__}). "
                                 "Check the API key and quota; sliders and plots still work.")
    interrupted = state.get("__interrupt__")
    status = "needs_approval" if interrupted else "answered"
    trace = state.get("trace", [])
    prompt, completion = state.get("tokens", [0, 0])
    ms = round((time.perf_counter() - started) * 1000)
    log_request(thread_id=thread_id, role=role, status=status, latency_ms=ms,
                llm_calls=state.get("calls", 0), prompt_tokens=prompt, completion_tokens=completion,
                tools=[line.split("(")[0] for line in trace])
    if interrupted:
        outside = ", ".join(interrupted[0].value["outside"])
        answer = f"Outside the trained ranges: {outside}. Results would be unreliable. Run anyway?"
    else:
        answer = state["messages"][-1]["content"]
    metrics = f"{state.get('calls', 0)} LLM calls, {prompt + completion} tokens, {ms} ms"
    return {"thread_id": thread_id, "status": status, "answer": answer,
            "trace": [*trace, metrics], "plot": state.get("plot")}


def _pending(request: Request, thread_id: str) -> bool:
    return bool(request.app.state.agent.get_state({"configurable": {"thread_id": thread_id}}).next)


@router.post("")
def chat(body: ChatRequest, request: Request, role: str = Depends(current_role)):
    thread_id = body.thread_id or uuid.uuid4().hex
    refusal = guard.check(body.message)
    if refusal:  # no LLM call, so no tokens spent
        log_request(thread_id=thread_id, role=role, status="blocked")
        return {"thread_id": thread_id, "status": "blocked", "answer": refusal, "trace": [], "plot": None}
    if _pending(request, thread_id):
        thread_id = uuid.uuid4().hex  # an unanswered or failed run: start a fresh conversation
    payload = {"messages": [{"role": "user", "content": body.message}],
               "calls": 0, "trace": [], "plot": None, "tokens": [0, 0]}
    return _run(request, payload, thread_id, role)


@router.post("/approve")
def approve(body: Approval, request: Request, role: str = Depends(current_role)):
    if body.approved and role == "viewer":
        log_request(thread_id=body.thread_id, role=role, status="forbidden")
        raise HTTPException(403, "Your role (viewer) cannot run predictions outside the trained ranges.")
    if not _pending(request, body.thread_id):
        raise HTTPException(409, "Nothing is waiting for approval in this conversation.")
    return _run(request, Command(resume=body.approved), body.thread_id, role)
