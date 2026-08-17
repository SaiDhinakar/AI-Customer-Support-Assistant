from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from utils.logger import logger

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ModuleNotFoundError:  # pragma: no cover
    from langchain.text_splitter import RecursiveCharacterTextSplitter


class RAGPipeline:
    """Simple retrieval-augmented generation pipeline backed by Chroma and sentence-transformers."""

    def __init__(
        self,
        docs_dir: str | Path | None = None,
        persist_dir: str | Path | None = None,
        collection_name: str = "support_docs",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 500,
        chunk_overlap: int = 60,
    ) -> None:
        self.docs_dir = Path(docs_dir) if docs_dir else Path(__file__).resolve().parents[1] / "docs"
        self.persist_dir = Path(persist_dir) if persist_dir else self.docs_dir.parent / ".rag_store"
        self.collection_name = collection_name
        self.model_name = model_name
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.embedding_model = SentenceTransformer(self.model_name)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        self._sync_index()

    def _extract_question_answer_pairs(self, source: str, text: str) -> list[dict[str, str]]:
        """Convert knowledge text into structured question/answer entries."""
        cleaned = text.strip()
        if not cleaned:
            return []

        pattern = re.compile(r"Q:\s*(.+?)\s*A:\s*(.+?)(?=\nQ:|\Z)", re.IGNORECASE | re.DOTALL)
        matches = pattern.findall(cleaned)
        if matches:
            pairs: list[dict[str, str]] = []
            for question, answer in matches:
                q = re.sub(r"\s+", " ", question).strip(" :-")
                a = re.sub(r"\s+", " ", answer).strip()
                if q and a:
                    pairs.append({"question": q, "answer": a, "source": source})
            if pairs:
                return pairs

        lower = cleaned.lower()
        if "return" in lower:
            return [{"question": "What is the return policy?", "answer": cleaned, "source": source}]
        if "shipping" in lower or "delivery" in lower or "track" in lower:
            return [{"question": "How long does shipping take?", "answer": cleaned, "source": source}]

        first_sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0] if re.search(r"[.!?]", cleaned) else cleaned
        question = first_sentence.strip().rstrip("?:.") or "What information is in this document?"
        return [{"question": question, "answer": cleaned, "source": source}]

    def _sync_index(self) -> None:
        """Load and index all text files from the docs directory into Chroma."""
        logger.info("Indexing documents from %s", self.docs_dir)
        documents = self._load_documents()
        if not documents:
            logger.warning("No documents found in %s", self.docs_dir)
            return

        records: list[dict[str, str]] = []
        for document in documents:
            for pair in self._extract_question_answer_pairs(document["source"], document["text"]):
                records.append(pair)

        if not records:
            return

        existing_ids = self.collection.get(include=[])["ids"]
        if existing_ids:
            self.collection.delete(ids=existing_ids)

        ids = [f"faq_{index}" for index in range(len(records))]
        embeddings = self.embedding_model.encode(
            [record["question"] for record in records],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=[record["question"] for record in records],
            metadatas=[
                {
                    "source": record["source"],
                    "question": record["question"],
                    "answer": record["answer"],
                }
                for record in records
            ],
        )

    def _load_documents(self) -> list[dict[str, str]]:
        """Read all supported documentation files from the docs directory."""
        if not self.docs_dir.exists():
            return []

        documents: list[dict[str, str]] = []
        for path in sorted(self.docs_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".txt", ".md", ".csv"}:
                continue
            try:
                file_text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                file_text = path.read_text(encoding="utf-8", errors="replace")
            if file_text.strip():
                documents.append({"source": path.name, "text": file_text.strip()})
        return documents

    def retrieve(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Return the most relevant question/answer records for a query."""
        if not query or not query.strip():
            return []

        query_embedding = self.embedding_model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        logger.info("Retrieving context for query: %s", query)
        items: list[dict[str, Any]] = []
        for doc, meta, distance in zip(
            results.get("documents", [[]])[0],
            results.get("metadatas", [[]])[0],
            results.get("distances", [[]])[0],
        ):
            item = {
                "text": doc,
                "question": meta.get("question") if isinstance(meta, dict) else doc,
                "answer": meta.get("answer") if isinstance(meta, dict) else doc,
                "source": meta.get("source") if isinstance(meta, dict) else None,
                "distance": float(distance),
                "score": max(0.0, 1.0 - float(distance)),
            }
            items.append(item)
        logger.info("Retrieved %s context chunks for query: %s", len(items), query)
        return items

    def answer(self, query: str, k: int = 3) -> str:
        """Answer a user question by looking up the matching question and returning its answer."""
        logger.info("Generating grounded answer for query: %s", query)
        matches = self.retrieve(query, k=k)
        if not matches:
            logger.warning("No matching context found for query: %s", query)
            return "I couldn’t find relevant information in the company knowledge base."

        best_match = matches[0]
        question = best_match.get("question") or query
        answer = best_match.get("answer") or best_match.get("text") or "I couldn’t find a matching answer."
        source = best_match.get("source") or "knowledge-base"
        return f"Q: {question}\nA: {answer}\nSource: {source}"


def create_rag_pipeline(*, docs_dir: str | Path | None = None, persist_dir: str | Path | None = None) -> RAGPipeline:
    return RAGPipeline(docs_dir=docs_dir, persist_dir=persist_dir)
