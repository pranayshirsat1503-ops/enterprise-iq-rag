
from fastapi import FastAPI

from backend.routes.chat import router as chat_router
from backend.routes.documents import router as documents_router

app = FastAPI(
    title="EnterpriseIQ API",
    description="Enterprise AI Knowledge Assistant powered by RAG",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Welcome to EnterpriseIQ API",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# Register chat routes
app.include_router(chat_router)
app.include_router(documents_router)