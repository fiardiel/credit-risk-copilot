from types import SimpleNamespace

from copilot.extract import MODEL, PROMPT_VERSION, TextSignals, extract_one

SIGNALS = TextSignals(mentions_other_debt=True, loan_reason="credit_card", financial_stress=1,
                      plan_specificity=2, employment_mentioned=True, income_change_mentioned=False)


class FakeClient:
    """Stands in for anthropic.Anthropic(): records what we send, returns a canned reply. No network."""

    def __init__(self, parsed_output, stop_reason="end_turn"):
        self.sent = None
        reply = SimpleNamespace(parsed_output=parsed_output, stop_reason=stop_reason)

        def parse(**kwargs):
            self.sent = kwargs
            return reply

        self.messages = SimpleNamespace(parse=parse)


def test_extract_one_returns_signals():
    assert extract_one(FakeClient(SIGNALS), "Paying off 3 cards.") == SIGNALS


def test_extract_one_none_on_refusal():
    assert extract_one(FakeClient(None, stop_reason="refusal"), "text") is None


def test_extract_one_none_on_max_tokens():
    assert extract_one(FakeClient(None, stop_reason="max_tokens"), "text") is None


def test_extract_one_sends_model_and_schema():
    client = FakeClient(SIGNALS)
    extract_one(client, "Paying off 3 cards.")
    assert client.sent["model"] == MODEL == "claude-haiku-5-5"
    assert client.sent["output_format"] is TextSignals
    assert "temperature" not in client.sent
    assert "Paying off 3 cards." in client.sent["messages"][0]["content"]


# ---- Task 5: batch helpers ----
import json

import pandas as pd

from copilot.extract import (BATCH_PRICE_IN, BATCH_PRICE_OUT, build_batch_requests,
                             estimate_cost, parse_batch_results)

ROWS = pd.DataFrame({"id": [11, 12, 13], "has_text": [True, False, True],
                     "desc_clean": ["Paying off 3 cards.", "", "Fixing my roof."]})


def test_build_batch_requests_skips_no_text():
    requests = build_batch_requests(ROWS)
    assert [r["custom_id"] for r in requests] == ["11", "13"]
    assert "Fixing my roof." in requests[1]["params"]["messages"][0]["content"]


def test_custom_ids_unique():
    ids = [r["custom_id"] for r in build_batch_requests(ROWS)]
    assert len(ids) == len(set(ids))


def _result(custom_id, kind, stop_reason="end_turn", text=""):
    message = SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])
    return SimpleNamespace(custom_id=custom_id, result=SimpleNamespace(type=kind, message=message))


def test_parse_batch_results_counts():
    results = [
        _result("11", "succeeded", text=json.dumps(SIGNALS.model_dump())),
        _result("12", "errored"),
        _result("13", "succeeded", stop_reason="max_tokens", text='{"mentions_other'),
        _result("14", "succeeded", text="not json at all"),
    ]
    df, counts = parse_batch_results(results)
    assert list(df.index) == [11]
    assert df.loc[11, "loan_reason"] == "credit_card"
    assert df.loc[11, "prompt_version"] == PROMPT_VERSION
    assert counts == {"succeeded": 1, "errored": 1, "refused_or_truncated": 1, "invalid_json": 1}


def test_estimate_cost():
    # one million notes x one million tokens each = 1e12 tokens -> price per MTok x 1e6
    assert estimate_cost(1_000_000, 1_000_000, 0) == BATCH_PRICE_IN * 1_000_000
    assert estimate_cost(1_000_000, 0, 1_000_000) == BATCH_PRICE_OUT * 1_000_000
    assert round(estimate_cost(100_000), 2) == 3.25  # 100k notes x (350 in + 60 out) at $0.05/$0.25


# ---- Task 5: spot check scoring ----
from copilot.extract import field_agreement


def test_field_agreement_per_field():
    claude = pd.DataFrame([SIGNALS.model_dump(), SIGNALS.model_dump()], index=[1, 2])
    human = claude.copy()
    human.loc[2, "financial_stress"] = 0                  # one disagreement out of two
    human["mentions_other_debt"] = ["TRUE", "yes"]        # hand-typed booleans still count as True
    human["employment_mentioned"] = [1.0, 1.0]            # a CSV column with blanks loads as floats
    agreement = field_agreement(human, claude)
    assert agreement["financial_stress"] == 0.5
    assert agreement["mentions_other_debt"] == 1.0
    assert agreement["loan_reason"] == 1.0
    assert agreement["employment_mentioned"] == 1.0
