import sys
import types

import ai


def test_template_message_high_vs_medium():
    high = ai.template_message("Emeka Okafor", "wedding cake", 28, "HIGH")
    medium = ai.template_message("Emeka Okafor", "wedding cake", 9, "MEDIUM")
    assert high != medium
    assert "Emeka" in high and "Okafor" not in high
    assert "wedding cake" in medium


def test_template_without_request_text():
    assert "about your" not in ai.template_message("Amaka", None, 20, "HIGH")


def test_first_name():
    assert ai.first_name("Emeka Okafor") == "Emeka"
    assert ai.first_name("") == "there"


def test_no_key_uses_template(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert ai.generate_followup("Emeka", "cake", 20, "HIGH")["source"] == "template"


def _install_fake_anthropic(monkeypatch, behaviour):
    """Replace the anthropic library with a fake so tests never call the network."""
    captured = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return behaviour()

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client_args"] = kwargs
            self.messages = FakeMessages()

    fake = types.ModuleType("anthropic")
    fake.Anthropic = FakeClient
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    return captured


def test_key_set_uses_claude(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    block = types.SimpleNamespace(type="text", text="Hi Emeka, how is the cake?  ")
    captured = _install_fake_anthropic(monkeypatch, lambda: types.SimpleNamespace(content=[block]))
    result = ai.generate_followup("Emeka Okafor", "wedding cake", 28, "HIGH")
    assert result == {"message": "Hi Emeka, how is the cake?", "source": "claude"}
    assert captured["max_tokens"] == 300


def test_only_minimal_data_is_sent_to_the_ai(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    block = types.SimpleNamespace(type="text", text="ok")
    captured = _install_fake_anthropic(monkeypatch, lambda: types.SimpleNamespace(content=[block]))
    ai.generate_followup("Emeka Okafor", "wedding cake", 28, "HIGH")
    sent = captured["messages"][0]["content"]
    assert "Emeka" in sent and "wedding cake" in sent and "28" in sent
    assert "Okafor" not in sent  # surname stays private


def test_ai_failure_falls_back_to_template(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def boom():
        raise RuntimeError("network down")

    _install_fake_anthropic(monkeypatch, boom)
    result = ai.generate_followup("Emeka", "cake", 20, "HIGH")
    assert result["source"] == "template"


def test_empty_ai_reply_falls_back(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    _install_fake_anthropic(monkeypatch, lambda: types.SimpleNamespace(content=[]))
    assert ai.generate_followup("Emeka", "cake", 20, "HIGH")["source"] == "template"
