"""LangGraph tool-calling agent. The LLM chooses inputs; only the CatBoost models produce numbers."""
import json
import operator
import os
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError, model_validator

from . import retrieval
from .predictor import UNITS
from .schemas import RANGES, Corner

MODEL = os.getenv("LLM_MODEL", "groq/openai/gpt-oss-120b")
MAX_LLM_CALLS = 4  # stops endless tool loops
SYSTEM = f"""You are the assistant for an AI datasheet of a two-stage op-amp.
Rules:
- Every performance number must come from the predict or sweep tool. Never estimate or recall one.
- For definitions, background, accuracy or reliability questions, call search_notes first and name the source.
- Do not work out rates, differences or ratios yourself. Quote only values the tools return.
- Do not say what wd physically is or does unless the notes say so.
- Defaults when unstated: corner tt, Vdd 1.8, temperature 25, wd 4. Say which defaults you used.
- The unit of wd is not documented. Never attach a unit to it.
- Trained ranges: {RANGES}. If the user asks outside them, call the tool anyway. Never ask for permission in text: the app shows the approval buttons.
- If a result is marked extrapolation, say it is unreliable.
- Refuse topics unrelated to this op-amp. Answer in at most 5 short sentences.
Outputs and units: {UNITS}"""


DEFAULTS = {"corner": "tt", "Vdd": 1.8, "temperature": 25.0, "wd": 4.0}


class Point(BaseModel):
    # null is allowed because LLMs often send it for inputs they leave unset
    corner: Corner | None = None
    Vdd: float | None = None
    temperature: float | None = None
    wd: float | None = None

    @model_validator(mode="after")
    def fill_defaults(self):
        for name, value in DEFAULTS.items():
            if getattr(self, name) is None:
                setattr(self, name, value)
        return self


class Sweep(Point):
    variable: str
    output: str
    start: float | None = None
    stop: float | None = None


class Search(BaseModel):
    query: str


ARGS = {"predict": Point, "sweep": Sweep, "search_notes": Search}
DESCRIPTIONS = {
    "predict": "All 17 op-amp outputs at one operating point.",
    "sweep": "One output while variable (Vdd, temperature or wd) goes from start to stop. Draws a plot.",
    "search_notes": "Search the op-amp notes for definitions and background.",
}
TOOLS = [{"type": "function", "function": {
    "name": n, "description": DESCRIPTIONS[n], "parameters": m.model_json_schema()}}
    for n, m in ARGS.items()]


def call_llm(messages: list[dict]) -> dict:
    from litellm import completion  # imported late: it is slow to load
    response = completion(model=MODEL, messages=messages, tools=TOOLS, temperature=0,
                     num_retries=0, timeout=20)
    msg, usage = response.choices[0].message, response.usage
    out = {"role": "assistant", "content": msg.content or "",
           "_usage": (usage.prompt_tokens, usage.completion_tokens)}
    if msg.tool_calls:
        out["tool_calls"] = [{"id": c.id, "type": "function", "function": {
            "name": c.function.name, "arguments": c.function.arguments}} for c in msg.tool_calls]
    return out


class State(TypedDict):
    messages: Annotated[list[dict], operator.add]
    calls: int
    trace: list[str]
    plot: dict | None
    tokens: list[int]  # [prompt, completion] for the current question


def _parse(call: dict):
    name = call["function"]["name"]
    if name not in ARGS:
        return name, None, f"unknown tool {name}"
    try:
        a = ARGS[name].model_validate_json(call["function"]["arguments"] or "{}")
    except ValidationError as e:
        return name, None, f"bad arguments: {e.errors()[0]['loc']} {e.errors()[0]['msg']}"
    if name == "sweep":
        if a.variable not in RANGES or a.output not in UNITS:
            return name, None, f"variable must be one of {list(RANGES)}, output one of {list(UNITS)}"
        a.start = RANGES[a.variable][0] if a.start is None else a.start
        a.stop = RANGES[a.variable][1] if a.stop is None else a.stop
    return name, a, None


def _outside(name: str, a) -> list[str]:
    """Which requested values fall outside the trained ranges."""
    if a is None or name == "search_notes":
        return []
    out = []
    for key, (lo, hi) in RANGES.items():
        swept = name == "sweep" and a.variable == key
        for v in ([a.start, a.stop] if swept else [getattr(a, key)]):
            if not lo <= v <= hi:
                out.append(f"{key}={v:g} (trained {lo:g} to {hi:g})")
    return out


def _sig(x: float) -> float:
    return float(f"{x:.4g}")


def build_agent(predictor, llm=call_llm):
    def model_node(state: State):
        history = state["messages"]
        # Send only the last two user turns, to stay inside free-tier token limits.
        turns = [i for i, m in enumerate(history) if m["role"] == "user"]
        recent = history[turns[-2] if len(turns) > 1 else 0:]
        reply = llm([{"role": "system", "content": SYSTEM}, *recent])
        used = reply.pop("_usage", (0, 0))  # must not be sent back to the LLM
        tokens = [t + u for t, u in zip(state["tokens"], used)]
        if state["calls"] + 1 >= MAX_LLM_CALLS and reply.get("tool_calls"):
            reply = {"role": "assistant", "content": "I stopped after too many tool calls. Please rephrase."}
        return {"messages": [reply], "calls": state["calls"] + 1, "tokens": tokens}

    def tool_node(state: State):
        calls = state["messages"][-1]["tool_calls"]
        parsed = [_parse(c) for c in calls]
        outside = sorted({w for n, a, _ in parsed for w in _outside(n, a)})
        # Human in the loop: the graph pauses here. This node re-runs from the top on resume.
        approved = interrupt({"outside": outside}) if outside else True
        results, trace, plot = [], list(state["trace"]), state["plot"]
        for call, (name, a, error) in zip(calls, parsed):
            extrapolating = bool(_outside(name, a))
            if error:
                result = {"error": error}
            elif extrapolating and not approved:
                result = {"error": "The user declined to run outside the trained ranges."}
            elif name == "search_notes":
                result = retrieval.search(a.query) or {"error": "nothing found in the notes"}
            elif name == "predict":
                out = predictor.predict([a.model_dump()])[0]
                result = {"inputs": a.model_dump(), "outputs": {k: _sig(v) for k, v in out.items()}}
            else:
                base = a.model_dump(include={"corner", "Vdd", "temperature", "wd"})
                xs = [round(a.start + i * (a.stop - a.start) / 24, 4) for i in range(25)]
                rows = [{**base, a.variable: x} for x in xs]
                outs = predictor.predict(rows)
                ys = [o[a.output] for o in outs]
                plot = {"variable": a.variable, "output": a.output, "unit": UNITS[a.output],
                        "points": [{"inputs": r, "outputs": o} for r, o in zip(rows, outs)]}
                result = {"variable": a.variable, "output": a.output, "unit": UNITS[a.output],
                          "min": _sig(min(ys)), "max": _sig(max(ys)),
                          "change_start_to_end": _sig(ys[-1] - ys[0]),
                          "samples": [[xs[i], _sig(ys[i])] for i in range(0, 25, 4)]}
            if extrapolating and approved and not error:
                result = {**result, "extrapolation": True}
            args = a.model_dump(exclude_none=True) if a else call["function"]["arguments"]
            trace.append(f"{name}({args})" + (f" -> {result['error']}" if "error" in result else ""))
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
        return {"messages": results, "trace": trace, "plot": plot}

    graph = StateGraph(State)
    graph.add_node("model", model_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", lambda s: "tools" if s["messages"][-1].get("tool_calls") else END)
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=InMemorySaver())
