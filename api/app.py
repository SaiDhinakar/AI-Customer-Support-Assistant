from __future__ import annotations

from fastapi import FastAPI

from api.routers import router

app = FastAPI(title="AI Customer Support Assistant")
app.include_router(router)
