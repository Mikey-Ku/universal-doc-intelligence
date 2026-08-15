"""The generation provider switch.

These matter because the whole point of the switch is that *only* the generator
moves. If the ollama path needed a real key, or if the cached client survived a
provider change, a benchmark run would quietly measure the wrong thing.
"""

import docintel.generate as generate
from docintel.config import settings


def _reset_client():
    generate._client = None
    generate._client_provider = None


def test_ollama_provider_needs_no_openai_key(monkeypatch):
    """A local model must not require a cloud credential to run the harness."""
    _reset_client()
    monkeypatch.setattr(settings, "generation_provider", "ollama")
    monkeypatch.setattr(settings, "openai_api_key", "")

    client = generate._get_client()

    assert "localhost:11434" in str(client.base_url)
    _reset_client()


def test_openai_provider_still_demands_a_key(monkeypatch):
    """The default path keeps its explicit failure instead of a late 401."""
    _reset_client()
    monkeypatch.setattr(settings, "generation_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", "")

    try:
        generate._get_client()
    except RuntimeError as exc:
        assert "OPENAI_API_KEY" in str(exc)
    else:  # pragma: no cover - only reached if the guard regresses
        raise AssertionError("expected a RuntimeError when the key is missing")
    _reset_client()


def test_switching_provider_rebuilds_the_client(monkeypatch):
    """A cached client keyed only on None would serve the previous provider.

    That is the failure that would make a benchmark report two runs of the same
    model, so it is asserted rather than assumed.
    """
    _reset_client()
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")

    monkeypatch.setattr(settings, "generation_provider", "openai")
    first = generate._get_client()

    monkeypatch.setattr(settings, "generation_provider", "ollama")
    second = generate._get_client()

    assert first is not second
    assert "localhost:11434" in str(second.base_url)
    _reset_client()
