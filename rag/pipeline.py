from __future__ import annotations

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

    def _sync_index(self) -> None:
        """Load and index all text files from the docs directory into Chroma."""
        logger.info("Indexing documents from %s", self.docs_dir)
        documents = self._load_documents()
        if not documents:
            logger.warning("No documents found in %s", self.docs_dir)
            return

        chunks: list[dict[str, str]] = []
        for document in documents:
            splits = self.text_splitter.split_text(document["text"])
            for split in splits:
                chunks.append({"text": split.strip(), "source": document["source"]})

        if not chunks:
            return

        existing_ids = self.collection.get(include=[])["ids"]
        if existing_ids:
            self.collection.delete(ids=existing_ids)

        ids = [f"doc_{index}" for index in range(len(chunks))]
        embeddings = self.embedding_model.encode(
            [chunk["text"] for chunk in chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[{"source": chunk["source"]} for chunk in chunks],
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
        """Return the most relevant document chunks for a query."""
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
                "source": meta.get("source") if isinstance(meta, dict) else None,
                "distance": float(distance),
                "score": max(0.0, 1.0 - float(distance)),
            }
            items.append(item)
        logger.info("Retrieved %s context chunks for query: %s", len(items), query)
        return items

    def answer(self, query: str, k: int = 3) -> str:
        """Answer a user question by grounding it in the retrieved document context."""
        logger.info("Generating grounded answer for query: %s", query)
        matches = self.retrieve(query, k=k)
        if not matches:
            logger.warning("No matching context found for query: %s", query)
            return "I couldn’t find relevant information in the company knowledge base."

        context = "\n\n".join(f"[{match['source']}] {match['text']}" for match in matches)
        lower_query = query.lower()

        if "return" in lower_query or "refund" in lower_query:
            for match in matches:
                text = match["text"].lower()
                if "return" in text or "refund" in text:
                    return match["text"]

        if "shipping" in lower_query or "delivery" in lower_query or "track" in lower_query or "order" in lower_query:
            for match in matches:
                text = match["text"].lower()
                if "delivery" in text or "shipping" in text or "track" in text or "order" in text:
                    return match["text"]

        return (
            "Based on the company documents, here is the relevant information:\n\n"
            + context
        )


def create_rag_pipeline(*, docs_dir: str | Path | None = None, persist_dir: str | Path | None = None) -> RAGPipeline:
    return RAGPipeline(docs_dir=docs_dir, persist_dir=persist_dir)
