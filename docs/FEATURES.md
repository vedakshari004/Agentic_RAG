# Feature Reference

## Core Pipeline

| Feature | Description | Phase |
|---------|-------------|-------|
| Adaptive retrieval | Skips retrieval for arithmetic/greetings | Core |
| Query optimization | LLM rewrites query for better retrieval | Core |
| Iterative refinement | Re-queries up to 3× if quality is poor | Core |
| Grounded citations | Answer includes [1][2] citation markers | Core |
| Fact checking | Validates claims against evidence | Core |

## Phase 2 — Query Decomposition
Complex questions (comparison/analytical, 6+ words) are split into focused sub-queries retrieved in parallel.

**Example:**
- Input: "Compare PostgreSQL vs MySQL performance and cost"
- Sub-queries: "PostgreSQL performance 2026", "MySQL performance 2026", "PostgreSQL pricing", "MySQL pricing", "PostgreSQL vs MySQL scalability"

## Phase 3 — Conversation Memory
- Per-session turn history (question + answer)
- Context injected into generator for follow-up awareness
- Backends: in-memory (default) or Redis
- User-scoped: `{user_id}:{session_id}`

## Phase 4 — Parallel Retrieval
All sources (vector, web, SQL) queried simultaneously via `ThreadPoolExecutor`.
- 10-second timeout per source
- Source failures isolated — others continue

## Phase 5 — Hybrid Evaluation
```
Overall = 0.40 × semantic_similarity
        + 0.30 × completeness
        + 0.20 × freshness
        + 0.10 × source_authority
```
- Semantic: OpenAI embeddings or keyword overlap fallback
- Freshness: year-aware date parsing from content/metadata
- Authority: domain whitelist (arxiv 0.95 → reddit 0.45)

## Phase 6 — JWT Authentication
- Register / Login / Refresh / Logout endpoints
- bcrypt password hashing
- Access tokens (30 min) + refresh tokens (7 days, rotatable)
- Enabled via `ENABLE_AUTH=true`

## Phase 7 — Multi-User Isolation
- Chroma collection per user: `rag-{user_id}`
- Memory scoped to `{user_id}:{session_id}`
- Upload indexes into caller's own collection

## Phase 8 — Streaming (SSE)
`POST /query/stream` — token-by-token streaming via Server-Sent Events.

## Phase 9 — Observability
- Structured JSON logging (structlog)
- `GET /metrics` — last 500 requests, per-node timings
- Optional LangSmith tracing via `LANGSMITH_API_KEY`

## Phase 10 — Extended Sources
| Source | Key Required | Install |
|--------|-------------|---------|
| GitHub | `GITHUB_TOKEN` | `pip install PyGithub` |
| YouTube | `YOUTUBE_API_KEY` | `pip install youtube-transcript-api` |
| Notion | `NOTION_API_KEY` | `pip install notion-client` |
| Google Drive | `GOOGLE_SERVICE_ACCOUNT_JSON` | `pip install google-api-python-client` |
| Local Folder | `LOCAL_FOLDERS=path1,path2` | No install |

## Phase 11 — RAGAS Evaluation
```bash
python -m evaluation.benchmark
```
Metrics: Faithfulness, Context Precision, Context Recall, Answer Relevancy

## Phase 12 — Configuration
- `src/config.py` — central settings with validation
- `.env.example` — template for all secrets
- Per-environment overrides (dev/staging/prod)

## Phase 13 — Security
- Rate limiting (30 req/min per IP)
- Prompt injection detection (regex patterns)
- SQL injection protection
- MIME + file size validation
- Secret masking in logs

## Phase 14 — Caching
- Query result cache (TTL 30 min)
- Redis backend with in-memory fallback
- Cache key: hash(question + sources + user_id)

## UI Features
- Multi-chat sessions (New Chat button)
- Chat history sidebar
- Dark theme with gradient design
- Score visualization bars (color-coded)
- Latency metrics per query
- Document index tracking per chat
- System status indicators
