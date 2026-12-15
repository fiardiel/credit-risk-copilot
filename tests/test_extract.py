from types import SimpleNamespace

from copilot.extract import MODEL, TextSignals, extract_one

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
