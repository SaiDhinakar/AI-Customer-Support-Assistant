import os

from agent.agent import SupportAgent


def test_support_agent_uses_ollama_base_url_and_env_key(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "test-key")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")

    agent = SupportAgent()

    assert agent.base_url == "https://ollama.com/v1"
    assert str(agent.client.base_url).rstrip("/") == "https://ollama.com/v1"
    assert agent.client.api_key == "test-key"
    assert agent.model == "llama3.2"
