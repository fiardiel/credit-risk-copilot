"""Hand-written tool-use loop: Claude asks for an applicant's risk reasons, our code looks them up."""

import json
from dataclasses import dataclass, field
from typing import Callable

from copilot.extract import MODEL

SYSTEM_PROMPT = """You write short credit notes for a loan analyst at a lending company.

For each applicant, call get_risk_explanation first. Then write 2-4 sentences:
- Start with a decision and the risk of default as a percentage. Decision rule: under 10% -> approve,
  10% to 25% -> review, over 25% -> decline.
- Name the top 2-3 reasons in plain words and say whether each raises or lowers the risk.
- Only use reasons the tool returned. Never invent a reason or a number.
- If the tool says the applicant was not found, say so and do not guess."""

RISK_TOOL = {
    "name": "get_risk_explanation",
    "description": "Look up one loan applicant: their predicted probability of default (0-1) and the top factors "
                   "behind it (feature, the applicant's value, direction 'up' = more risk or 'down' = less risk, "
                   "and size).",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {"applicant_id": {"type": "string", "description": "The applicant's id."}},
        "required": ["applicant_id"],
        "additionalProperties": False,
    },
}

# Returns {"applicant_id", "default_probability", "factors": [...]}; raises KeyError for an unknown id.
Lookup = Callable[[str], dict]


@dataclass
class AgentResult:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    turns: int = 0
    stopped_by_cap: bool = False


def _text(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text")


def _run_tool(block, lookup: Lookup) -> dict:
    """One tool_use block -> one tool_result block. Errors go back to Claude instead of crashing."""
    result = {"type": "tool_result", "tool_use_id": block.id, "is_error": False}
    try:
        if block.name != RISK_TOOL["name"]:
            raise KeyError(f"unknown tool {block.name}")
        result["content"] = json.dumps(lookup(block.input["applicant_id"]))
    except KeyError:
        result["content"] = f"Applicant {block.input.get('applicant_id')} was not found."
        result["is_error"] = True
    return result


def run_agent(client, question: str, lookup: Lookup, max_turns: int = 5) -> AgentResult:
    """Ask Claude `question`; run every tool call it makes; stop at its answer or after max_turns requests."""
    messages = [{"role": "user", "content": question}]
    calls = []

    def ask():
        return client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM_PROMPT,
                                      tools=[RISK_TOOL], messages=messages)

    response, turns = ask(), 1
    while response.stop_reason == "tool_use":
        if turns >= max_turns:
            return AgentResult(_text(response), calls, turns, stopped_by_cap=True)
        messages.append({"role": "assistant", "content": response.content})  # whole content, thinking included
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        calls += [b.input for b in tool_uses]
        messages.append({"role": "user", "content": [_run_tool(b, lookup) for b in tool_uses]})
        response, turns = ask(), turns + 1
    return AgentResult(_text(response), calls, turns)
