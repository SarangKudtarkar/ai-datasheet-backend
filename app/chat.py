import logging
import uuid

from fastapi import APIRouter, HTTPException, Request
from langgraph.types import Command
from pydantic import BaseModel, Field

router = APIRouter(prefix="/v1/chat")
log = logging.getLogger("uvicorn.error")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    thread_id: str | None = Field(default=None, max_length=64)


class Approval(BaseModel):
    thread_id: str = Field(max_length=64)
    approved: bool


def _run(request: Request, payload, thread_id: str):
    agent = request.app.state.agent
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state = agent.invoke(payload, config)
    except Exception as e:  # LLM key, quota or network problems
        log.exception("chat failed")
        raise HTTPException(503, f"The language model call failed ({type(e).__name__}). "
                                 "Check the API key and quota; sliders and plots still work.")
    base = {"thread_id": thread_id, "trace": state.get("trace", []), "plot": state.get("plot")}
    if state.get("__interrupt__"):
        outside = ", ".join(state["__interrupt__"][0].value["outside"])
        return {**base, "status": "needs_approval",
                "answer": f"Outside the trained ranges: {outside}. Results would be unreliable. Run anyway?"}
    return {**base, "status": "answered", "answer": state["messages"][-1]["content"]}


def _pending(request: Request, thread_id: str) -> bool:
    return bool(request.app.state.agent.get_state({"configurable": {"thread_id": thread_id}}).next)


@router.post("")
def chat(body: ChatRequest, request: Request):
    thread_id = body.thread_id or uuid.uuid4().hex
    if _pending(request, thread_id):
        thread_id = uuid.uuid4().hex  # an unanswered or failed run: start a fresh conversation
    payload = {"messages": [{"role": "user", "content": body.message}],
               "calls": 0, "trace": [], "plot": None}
    return _run(request, payload, thread_id)


@router.post("/approve")
def approve(body: Approval, request: Request):
    if not _pending(request, body.thread_id):
        raise HTTPException(409, "Nothing is waiting for approval in this conversation.")
    return _run(request, Command(resume=body.approved), body.thread_id)
