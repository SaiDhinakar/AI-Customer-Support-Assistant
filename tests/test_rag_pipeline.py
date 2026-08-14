from pathlib import Path

from rag.pipeline import RAGPipeline


def test_rag_retrieves_return_policy_documents():
    docs_dir = Path(__file__).resolve().parents[1] / "docs"
    rag = RAGPipeline(docs_dir=docs_dir, persist_dir=Path(__file__).resolve().parents[1] / ".rag_test_chroma")

    results = rag.retrieve("What is the return policy?", k=3)

    assert results
    assert any("return products within 7 days" in result["text"].lower() for result in results)


def test_rag_builds_answer_from_document_context():
    docs_dir = Path(__file__).resolve().parents[1] / "docs"
    rag = RAGPipeline(docs_dir=docs_dir, persist_dir=Path(__file__).resolve().parents[1] / ".rag_test_chroma")

    answer = rag.answer("What is the return policy?")

    assert "return" in answer.lower()
    assert "7 days" in answer

