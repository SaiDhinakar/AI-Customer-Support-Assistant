from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from agent.agent import CustomerSupportAgent
from api.models import ChatRequest, ChatResponse, UploadMessage
from rag.pipeline import RAGPipeline
from utils.logger import logger

BASE_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = BASE_DIR / "docs"

router = APIRouter()
agent = CustomerSupportAgent(rag_pipeline=RAGPipeline(docs_dir=DOCS_DIR))


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    logger.info("API request: /chat message=%s", payload.message)
    try:
        response = agent.process_message(payload.message)
        logger.info("API response: /chat response=%s", response)
        return ChatResponse(response=response)
    except Exception as exc:  # pragma: no cover
        logger.exception("Error in /chat for message: %s", payload.message)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/upload", response_model=UploadMessage)
async def upload_document(file: UploadFile = File(...)) -> UploadMessage:
    logger.info("API request: /upload file=%s", file.filename)
    if file.filename is None or not file.filename.endswith((".txt", ".md")):
        logger.warning("Rejected upload for unsupported file: %s", file.filename)
        raise HTTPException(status_code=400, detail="Only .txt and .md files are supported.")

    try:
        content = await file.read()
    except Exception as exc:  # pragma: no cover
        logger.exception("Failed to read uploaded file: %s", file.filename)
        raise HTTPException(status_code=400, detail="Unable to read uploaded file.") from exc

    destination = DOCS_DIR / file.filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    logger.info("Saved uploaded document to %s", destination)

    try:
        agent.rag = RAGPipeline(docs_dir=DOCS_DIR)
        logger.info("Knowledge base rebuilt after upload: %s", file.filename)
    except Exception as exc:  # pragma: no cover
        logger.exception("Failed to rebuild knowledge base for upload: %s", file.filename)
        raise HTTPException(status_code=500, detail=f"Failed to rebuild knowledge base: {exc}") from exc

    return UploadMessage(message=f"Document {file.filename} uploaded successfully.")
