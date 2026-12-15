import copy
from types import SimpleNamespace

from copilot.agent import RISK_TOOL, run_agent


def _tool_call(applicant_id, call_id="call_1"):
    block = SimpleNamespace(type="tool_use", id=call_id, name="get_risk_explanation",
                            input={"applicant_id": applicant_id})
    return SimpleNamespace(stop_reason="tool_use", content=[block])


def _answer(text):
    return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])


class ScriptedClient:
    """Stands in for anthropic.Anthropic(): replies from a queue and keeps a copy of every request. No network."""

    def __init__(self, replies, repeat_last=False):
        self.replies, self.repeat_last, self.requests = list(replies), repeat_last, []

        def create(**kwargs):
            self.requests.append(copy.deepcopy(kwargs))
            return self.replies[0] if self.repeat_last and len(self.replies) == 1 else self.replies.pop(0)

        self.messages = SimpleNamespace(create=create)


def test_agent_calls_tool_then_answers():
    looked_up = []

    def lookup(applicant_id):
        looked_up.append(applicant_id)
        return {"applicant_id": applicant_id, "default_probability": 0.28, "factors": []}

    client = ScriptedClient([_tool_call("42"), _answer("Applicant 42: review.")])
    result = run_agent(client, "Should we approve applicant 42?", lookup)

    assert result.tool_calls == [{"applicant_id": "42"}]
    assert result.text == "Applicant 42: review."
    assert looked_up == ["42"] and result.turns == 2 and not result.stopped_by_cap
    assert client.requests[0]["tools"] == [RISK_TOOL]


def test_agent_unknown_id_sends_error_result():
    def lookup(applicant_id):
        raise KeyError(applicant_id)

    client = ScriptedClient([_tool_call("999"), _answer("I can't find applicant 999.")])
    result = run_agent(client, "Explain applicant 999", lookup)

    last_message = client.requests[1]["messages"][-1]
    assert last_message["role"] == "user"
    assert last_message["content"][0]["type"] == "tool_result"
    assert last_message["content"][0]["tool_use_id"] == "call_1"
    assert last_message["content"][0]["is_error"] is True
    assert result.text == "I can't find applicant 999."


def test_agent_stops_at_max_turns():
    client = ScriptedClient([_tool_call("42")], repeat_last=True)
    result = run_agent(client, "Explain applicant 42", lambda i: {"applicant_id": i}, max_turns=5)
    assert result.turns == 5 and result.stopped_by_cap is True
