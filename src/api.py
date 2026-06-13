from __future__ import annotations

import json
import uuid
from typing import Any, AsyncIterator, Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.auth.dependencies import get_auth_service, get_current_user, get_optional_user
from src.auth.models import User
from src.auth.service import AuthService
from src.graph.workflow import AgenticRAGEngine
from src.ingest import extract_text
from src.observability.metrics import get_metrics_store

app = FastAPI(title="agentic-rag-engine", version="0.3.0")
engine = AgenticRAGEngine()
metrics = get_metrics_store()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Auth request / response models
# ─────────────────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=8)
    email: str = Field(default="")


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = 1800  # seconds


class RefreshRequest(BaseModel):
    refresh_token: str


# ─────────────────────────────────────────────────────────────────────────────
# Query request / response models
# ─────────────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    sources: list[str] = Field(default_factory=list)
    max_iterations: int = Field(default=3, ge=1, le=3)
    session_id: str = Field(default="default", min_length=1, max_length=128)


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    evaluation: dict[str, Any] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)
    iteration_count: int
    retrieval_trace: list[dict[str, Any]] = Field(default_factory=list)
    fact_check: list[dict[str, Any]] = Field(default_factory=list)
    unanswerable_points: list[str] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list)
    session_id: str = "default"
    request_id: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Phase 6: Auth endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    auth: AuthService = Depends(get_auth_service),
) -> dict[str, str]:
    try:
        user = auth.register(payload.username, payload.password, payload.email)
        return {"message": "User registered successfully.", "user_id": user.id}
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@app.post("/auth/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    auth: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    user = auth.authenticate(payload.username, payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    access_token = auth.create_access_token(user.id, user.username)
    refresh_token, _ = auth.create_refresh_token(user.id)
    return TokenResponse(access_token=access_token, refresh_token=refresh_token)


@app.post("/auth/refresh", response_model=TokenResponse)
def refresh_token(
    payload: RefreshRequest,
    auth: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    access_token = auth.refresh_access_token(payload.refresh_token)
    if not access_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired refresh token.")
    # Issue new refresh token
    import jwt as _jwt
    from jose import jwt as jose_jwt
    decoded = auth.decode_access_token(access_token)
    new_refresh, _ = auth.create_refresh_token(decoded["sub"])
    auth.logout(payload.refresh_token)  # rotate old refresh token
    return TokenResponse(access_token=access_token, refresh_token=new_refresh)


@app.post("/auth/logout")
def logout(
    payload: RefreshRequest,
    auth: AuthService = Depends(get_auth_service),
    current_user: User = Depends(get_current_user),
) -> dict[str, str]:
    auth.logout(payload.refresh_token)
    return {"message": "Logged out successfully."}


@app.get("/auth/me")
def me(current_user: User = Depends(get_current_user)) -> dict[str, str]:
    return {
        "user_id": current_user.id,
        "username": current_user.username,
        "email": current_user.email,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Core endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "agentic-rag-engine",
        "version": "0.3.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(
    payload: QueryRequest,
    current_user: User = Depends(get_current_user),
) -> QueryResponse:
    request_id = str(uuid.uuid4())
    req_metrics = metrics.new_request(
        payload.question,
        user_id=current_user.id,
        session_id=payload.session_id,
    )
    req_metrics.request_id = request_id

    try:
        state = engine.run(
            question=payload.question,
            sources=payload.sources,
            max_iterations=payload.max_iterations,
            session_id=payload.session_id,
            user_id=current_user.id,
            request_id=request_id,
        )
        metrics.finish_request(req_metrics, state)
        return QueryResponse(
            answer=state.get("answer", ""),
            confidence=float(state.get("confidence", 0.0) or 0.0),
            evaluation=state.get("evaluation", {}),
            sources=state.get("sources", []),
            iteration_count=int(state.get("iteration_count", 0)),
            retrieval_trace=state.get("retrieval_trace", []),
            fact_check=state.get("fact_check", []),
            unanswerable_points=state.get("unanswerable_points", []),
            sub_queries=state.get("sub_queries", []),
            session_id=payload.session_id,
            request_id=request_id,
        )
    except Exception as e:
        metrics.record_error(req_metrics, str(e))
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Phase 8: Streaming endpoint
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/query/stream")
async def query_stream(
    payload: QueryRequest,
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """
    Server-Sent Events streaming endpoint.

    Events:
        data: {"type": "token",    "content": "..."}\n\n
        data: {"type": "metadata", "sources": [...], "confidence": 0.9, ...}\n\n
        data: {"type": "done"}\n\n
    """
    request_id = str(uuid.uuid4())

    async def event_stream() -> AsyncIterator[str]:
        # ── Step 1: Run retrieval pipeline synchronously ──────────────────
        # We run the full graph but intercept at the generator stage for streaming.
        # The simplest safe approach: run retrieval + evaluation, then stream generation.
        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        loop = asyncio.get_event_loop()

        # Run retrieval pipeline in thread pool (blocking)
        with ThreadPoolExecutor(max_workers=1) as pool:
            state = await loop.run_in_executor(
                pool,
                lambda: engine.run(
                    question=payload.question,
                    sources=payload.sources,
                    max_iterations=payload.max_iterations,
                    session_id=payload.session_id,
                    user_id=current_user.id,
                    request_id=request_id,
                ),
            )

        # ── Step 2: Stream the already-generated answer token by token ────
        # If LLM is available we re-stream; otherwise chunk the cached answer.
        answer = state.get("answer", "")
        docs = state.get("retrieved_docs", [])

        context_lines = []
        for idx, doc in enumerate(docs[:6], start=1):
            snippet = doc.get("content", "").replace("\n", " ")[:360]
            context_lines.append(f"[{idx}] source={doc.get('source', 'unknown')} | {snippet}")

        system_prompt = (
            "Synthesize a clear, well-structured answer grounded in the retrieved context. "
            "Include citation markers like [1], [2]. Be concise and informative."
        )
        user_prompt = f"Question: {payload.question}\n\nContext:\n" + "\n".join(context_lines)

        if engine.nodes.llm.available and context_lines:
            async for token in engine.nodes.llm.stream_text_response(system_prompt, user_prompt):
                event = json.dumps({"type": "token", "content": token})
                yield f"data: {event}\n\n"
        else:
            # Chunk the pre-computed answer into ~10-char pieces
            for i in range(0, len(answer), 10):
                chunk = answer[i:i + 10]
                event = json.dumps({"type": "token", "content": chunk})
                yield f"data: {event}\n\n"

        # ── Step 3: Send metadata ─────────────────────────────────────────
        metadata_event = json.dumps({
            "type": "metadata",
            "request_id": request_id,
            "sources": state.get("sources", []),
            "confidence": float(state.get("confidence", 0.0) or 0.0),
            "iteration_count": int(state.get("iteration_count", 0)),
            "evaluation": state.get("evaluation", {}),
            "sub_queries": state.get("sub_queries", []),
        })
        yield f"data: {metadata_event}\n\n"
        yield "data: {\"type\": \"done\"}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Phase 9: Observability endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/metrics")
def get_metrics(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    """Returns aggregated performance metrics for the last 500 requests."""
    return metrics.summary()


# ─────────────────────────────────────────────────────────────────────────────
# Document upload (Phase 7: user-isolated)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Upload and index documents into the current user's vector collection."""
    docs: list[dict[str, Any]] = []
    for file in files:
        content = await file.read()
        text = extract_text(file.filename, content)
        if not text:
            continue
        docs.append({
            "content": text,
            "source": file.filename,
            "metadata": {
                "source": file.filename,
                "content_type": file.content_type or "unknown",
                "user_id": current_user.id,
            },
        })

    # Phase 7: use user-namespaced vector collection
    user_retriever = engine.nodes.vector_retriever.for_user(current_user.id)
    indexed = user_retriever.add_documents(docs)
    return {
        "indexed_documents": indexed,
        "received_files": len(files),
        "collection": f"rag-{current_user.id}" if current_user.id != "anonymous" else "agentic-rag-engine",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Memory management
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/memory/clear")
def clear_memory(
    session_id: str = "default",
    current_user: User = Depends(get_current_user),
) -> dict[str, str]:
    memory_key = f"{current_user.id}:{session_id}"
    engine.memory.clear(memory_key)
    return {"status": "cleared", "session_id": session_id}


# ─────────────────────────────────────────────────────────────────────────────
# Phase 10: Retriever registry info endpoint
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/sources")
def available_sources() -> dict[str, Any]:
    """List all retriever sources and their availability status."""
    return {
        "built_in": {
            "vector": True,
            "web": engine.nodes.web_retriever.available,
            "sql": True,
        },
        "extended": {
            "github": bool(__import__("os").getenv("GITHUB_TOKEN")),
            "youtube": bool(__import__("os").getenv("YOUTUBE_API_KEY")),
            "notion": bool(__import__("os").getenv("NOTION_API_KEY")),
            "gdrive": bool(
                __import__("os").getenv("GOOGLE_SERVICE_ACCOUNT_JSON")
                or __import__("os").getenv("GOOGLE_CREDENTIALS_JSON")
            ),
            "local": bool(__import__("os").getenv("LOCAL_FOLDERS")),
        },
    }
