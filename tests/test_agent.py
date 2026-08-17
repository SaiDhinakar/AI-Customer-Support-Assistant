import os

from agent.agent import CustomerSupportAgent, SupportAgent


def test_support_agent_uses_ollama_base_url_and_env_key(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "test-key")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")

    agent = SupportAgent()

    assert agent.base_url == "https://ollama.com/v1"
    assert str(agent.client.base_url).rstrip("/") == "https://ollama.com/v1"
    assert agent.client.api_key == "test-key"
    assert agent.model == "llama3.2"

def test_customer_support_agent_passes_retrieved_context_to_llm():
    class DummyLLM:
        def __init__(self):
            self.calls = []

        def chat(self, message, *, system_prompt=None):
            self.calls.append({"message": message, "system_prompt": system_prompt})
            return "Generated from context"

    class DummyRag:
        def retrieve(self, query, k=3):
            return [{"source": "return_policy.txt", "text": "Customers can return products within 7 days of delivery."}]

    llm = DummyLLM()
    agent = CustomerSupportAgent(rag_pipeline=DummyRag(), llm=llm)

    response = agent.process_message("What is the return policy?")

    assert response == "Generated from context"
    assert len(llm.calls) == 1
    assert "Customers can return products within 7 days of delivery." in llm.calls[0]["system_prompt"]
