"""Mechanics test for the LLM backend using a scripted fake client (no network, no key).

Verifies: tool calls are dispatched, tool results are returned with matching ids, a missing
cap_check triggers the harness reminder, unknown tools return an error as data, and the
final text is returned. It does NOT test model quality.   Run: python -m tests.test_llm_loop_mock
"""
import json
from types import SimpleNamespace as NS

from src.live_demo import build_context
from src.llm_anthropic import run_llm_agent


def block(type_, **kw):
    return NS(type=type_, **kw)


class FakeMessages:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def create(self, **kw):
        snap = dict(kw)
        snap["messages"] = list(kw["messages"])   # snapshot: the loop keeps appending to the live list
        self.calls.append(snap)
        return self.script.pop(0)


class FakeClient:
    def __init__(self, script):
        self.messages = FakeMessages(script)


def main():
    ctx = build_context()
    script = [
        NS(stop_reason="tool_use", content=[
            block("tool_use", id="t1", name="get_roster_needs", input={}),
            block("tool_use", id="t2", name="get_board_candidates", input={"pick": ctx["pick"]}),
            block("tool_use", id="t3", name="no_such_tool", input={})]),
        # tries to finish without cap_check -> harness must push back
        NS(stop_reason="end_turn", content=[block("text", text="draft briefing without cap")]),
        NS(stop_reason="tool_use", content=[
            block("tool_use", id="t4", name="cap_check", input={"pick": ctx["pick"]}),
            block("tool_use", id="t5", name="get_news", input={"cand_ids": ["P01", "P10"]})]),
        NS(stop_reason="end_turn", content=[block("text", text="FINAL BRIEFING")]),
    ]
    client = FakeClient(script)
    out = run_llm_agent(ctx, client=client)
    assert out["text"] == "FINAL BRIEFING", out
    called = [t["tool"] for t in out["trace"]]
    assert called == ["get_roster_needs", "get_board_candidates", "no_such_tool", "cap_check", "get_news"], called
    calls = client.messages.calls
    assert len(calls) == 4
    # the second request must carry tool_results for t1..t3 with matching ids
    results = calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2", "t3"]
    assert "error" in json.loads(results[2]["content"])
    assert "needs" in json.loads(results[0]["content"])
    # reminder was injected exactly once before the cap_check call
    reminders = [m for m in calls[2]["messages"] if isinstance(m["content"], str) and "cap_check" in m["content"]]
    assert len(reminders) == 1
    # cap tool output consistent with the direct function
    cap = json.loads(calls[3]["messages"][-1]["content"][0]["content"])
    assert cap["pick"] == ctx["pick"] and cap["feasible_class"] is True
    print("PASS: LLM loop mechanics (mock client). Not a live-API test.")


if __name__ == "__main__":
    main()
