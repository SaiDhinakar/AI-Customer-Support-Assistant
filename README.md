# AI Customer Support Assistant

An AI-powered customer support assistant built with Python, RAG, OpenAI-compatible Ollama integration, FastAPI, and a lightweight tool layer for order lookup and support ticket creation.

## Project Overview

This project is designed for an e-commerce support workflow where the assistant can:

- answer questions from company knowledge documents via a Retrieval-Augmented Generation (RAG) pipeline
- check customer order status from local JSON data
- create support tickets for customer issues
- use a conversational agent pattern for multi-turn interactions
- expose APIs for chat and document uploads
- log requests, agent decisions, tool calls, and retrieval context

## Features

- ChromaDB-backed vector store for document retrieval
- Sentence-transformers embeddings
- OpenAI-compatible Ollama client integration using the configured API key
- RAG-based policy and FAQ answers grounded in retrieved documents
- Tool-driven order status and ticket creation flow
- FastAPI endpoints for chat and uploads
- Structured logging to a local log file

## Project Structure

```text
AI-Customer-Support-Assistant/
├── agent/
│   ├── __init__.py
│   └── agent.py
├── api/
│   ├── __init__.py
│   ├── app.py
│   ├── models.py
│   └── routers.py
├── data/
│   ├── orders.json
│   └── tickets.json
├── docs/
│   ├── faq.txt
│   ├── return_policy.txt
│   └── shipping_info.txt
├── logs/
│   └── customer_support.log
├── rag/
│   ├── __init__.py
│   └── pipeline.py
├── tests/
│   ├── test_agent.py
│   ├── test_api.py
│   └── test_rag_pipeline.py
├── tools/
│   ├── __init__.py
│   └── support_tools.py
├── .env
├── .gitignore
├── main.py
├── pyproject.toml
├── task.md
└── README.md
```

## Setup

### 1. Clone and open the project

```bash
cd AI-Customer-Support-Assistant
```

### 2. Create and activate the virtual environment

This project uses `uv`.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
uv pip install --python .venv -e .
```

### 4. Configure environment variables

Create a `.env` file in the project root with:

```env
OLLAMA_API_KEY=your_api_key_here
OLLAMA_MODEL=llama3.2
```

The app is configured to use the Ollama-compatible OpenAI base URL:

```text
https://ollama.com/v1
```

## Running the Application

### Start the FastAPI app

```bash
uv run main.py
```

Then open:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

### Health Check

```http
GET /health
```

### Chat

```http
POST /chat
```

Request body:

```json
{
  "message": "Where is my order ORD123?"
}
```

Example response:

```json
{
  "response": "Order ID: ORD123\nCustomer: Ravi Kumar\nStatus: Shipped\nExpected Delivery: 2026-03-20"
}
```

### Upload Knowledge Document

```http
POST /upload
```

Upload a `.txt` or `.md` file. The uploaded file is stored in the docs folder and the knowledge base is rebuilt.

## RAG Flow

The RAG pipeline:

1. loads docs from the docs folder
2. splits text into chunks
3. embeds chunks using sentence-transformers
4. stores embeddings in ChromaDB
5. retrieves relevant chunks for a user query
6. passes the retrieved context to the LLM for answer generation

## Tool Logic

### Order Status Tool

Checks an order ID from the local JSON data file and returns:

- order ID
- customer name
- current status
- expected delivery date

### Ticket Creation Tool

Creates a support ticket entry in the local tickets JSON data file.

## Logging

The project logs:

- user queries
- retrieval context
- tool calls
- agent decisions
- API requests/responses
- errors and exceptions

Logs are stored in:

```text
logs/customer_support.log
```

## Testing

Run tests with:

```bash
uv run pytest -q
```

## Notes

- This project uses a working local document-based retrieval flow and is designed to be extended with more tools, memory, or a stronger LangChain agent layer.
- The LLM integration is intentionally OpenAI-compatible and works with Ollama via the configured base URL.
