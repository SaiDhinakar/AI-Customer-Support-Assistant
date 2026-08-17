from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from rag.pipeline import RAGPipeline
from tools.support_tools import check_order_status, create_ticket
from utils.logger import logger


class SupportAgent:
    """OpenAI-compatible chat client backed by Ollama at https://ollama.com/v1."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str = "https://ollama.com/v1",
        env_path: str | Path | None = None,
    ) -> None:
        env_file = Path(env_path) if env_path else Path(__file__).resolve().parents[1] / ".env"
        load_dotenv(env_file)

        self.model = model or os.getenv("OLLAMA_MODEL", "gpt-oss:20b")
        self.api_key = api_key or os.getenv("OLLAMA_API_KEY", "ollama")
        self.base_url = base_url.rstrip("/")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chat(self, message: str, *, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": message})

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
        )
        return completion.choices[0].message.content or ""


class CustomerSupportAgent:
    """Tool-aware support agent that combines RAG, order lookup, and ticket creation."""

    def __init__(
        self,
        rag_pipeline: RAGPipeline | None = None,
        llm: SupportAgent | None = None,
    ) -> None:
        self.rag = rag_pipeline or RAGPipeline()
        self.llm = llm or SupportAgent()
        self.history: list[dict[str, str]] = []

    def _extract_order_id(self, message: str) -> str | None:
        match = re.search(r"(?<![A-Z])((?:ORD\d+[A-Z0-9]*))\b", message.upper())
        return match.group(1) if match else None

    def _build_context_response(self, message: str) -> str:
        logger.info("Agent processing message: %s", message)
        order_id = self._extract_order_id(message)
        lower = message.lower()

        if any(term in lower for term in ["return", "refund", "policy", "shipping", "delivery", "cancel"]):
            logger.info("Agent decision: retrieve doc context and pass it to the LLM.")
            context_docs = self.rag.retrieve(message, k=3)
            context_text = "\n\n".join(
                f"[{doc.get('source') or 'knowledge-base'}] Question: {doc.get('question') or doc.get('text') or 'Unknown'}\nAnswer: {doc.get('answer') or doc.get('text') or 'No answer available'}"
                for doc in context_docs
            )
            system_prompt = (
                "You are a customer support assistant. Use only the retrieved company documents below to answer the user's question. "
                "Do not invent facts. If the answer is not in the documents, say so.\n\n"
                f"Retrieved context:\n{context_text}"
            )
            try:
                llm_response = self.llm.chat(message, system_prompt=system_prompt)
                if order_id:
                    try:
                        order = check_order_status(order_id)
                        return (
                            f"{llm_response}\n\n"
                            f"Order details for {order_id}: Customer: {order['customer_name']}; "
                            f"Status: {order['status']}; Expected Delivery: {order['expected_delivery']}"
                        )
                    except ValueError:
                        return llm_response
                return llm_response
            except Exception as exc:
                logger.exception("LLM context-based answer failed for query: %s", message)
                return self.rag.answer(message)

        if order_id:
            logger.info("Agent decision: use order tool for order_id=%s", order_id)
            try:
                order = check_order_status(order_id)
                return (
                    f"Order ID: {order['order_id']}\n"
                    f"Customer: {order['customer_name']}\n"
                    f"Status: {order['status']}\n"
                    f"Expected Delivery: {order['expected_delivery']}"
                )
            except ValueError:
                return f"I couldn't find order {order_id}. Please check the order ID and try again."

        if any(term in lower for term in ["issue", "problem", "not arrived", "delayed", "complaint", "support"]):
            logger.info("Agent decision: use ticket tool for complaint/support request.")
            result = create_ticket(message)
            return result["message"]

        try:
            logger.info("Agent decision: use LLM fallback for generic query.")
            return self.llm.chat(message, system_prompt="Answer using the company's documents and tools. Keep it concise and factual.")
        except Exception as exc:
            logger.exception("LLM fallback failed for query: %s", message)
            return self.rag.answer(message)

    def process_message(self, message: str) -> str:
        response = self._build_context_response(message)
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": response})
        return response


__all__ = ["SupportAgent", "CustomerSupportAgent"]
