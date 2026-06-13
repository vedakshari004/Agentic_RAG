# Architecture Review — Agentic RAG Engine

_Generated: 2026-06-01_

---

## 1. Current Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        FastAPI / Streamlit                       │
│  POST /query   POST /upload   GET /health   streamlit run demo  │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                    AgenticRAGEngine.run()
                            │
              ┌─────────────▼──────────────┐
              │       LangGraph Graph       │
              │                            │
              │  START                     │
              │    │                       │
              │    ▼                       │
              │  QUERY_ANALYZER            │
              │    │                       │
              │    ├─(needs_retrieval=F)──►GENERATOR
              │    │                       │    │
              │    └─(needs_retrieval=T)──►RETRIEVER
              │                            │    │
              │                            ▼    │
              │                        EVALUATOR│
              │                            │    │
              │             (good_enough=T)─┴──►GENERATOR
              │             (good_enough=F, iter<3)──►RETRIEVER (loop)
              │                                 │
              │                            FACT_CHECKER
              │                                 │
              │                               END
              └─────────────────────────────────┘
```

---

## 2. Existing Workflow Explanation

The system implements **Adaptive RAG** — it decides whether to retrieve at all, which sources
to use, and whether the retrieved evidence is good enough before generating an answer.

| Step | Node | Responsibility |
|------|------|---------------|
| 1 | QUERY_ANALYZER | Classify query type, decide if retrieval needed, optimize query |
| 2 | RETRIEVER | Fetch docs from vector/web/SQL based on query type |
| 3 | EVALUATOR | Score relevance/completeness/freshness; refine query if poor |
| 4 | GENERATOR | Synthesize grounded answer with citations |
| 5 | FACT_CHECKER | Validate claims against evidence |

The loop between EVALUATOR → RETRIEVER allows up to `max_iterations` (default 3) refinement passes.

---

## 3. Current LangGraph Flow

```python
START → QUERY_ANALYZER
QUERY_ANALYZER → RETRIEVER       (if needs_retrieval=True)
QUERY_ANALYZER → GENERATOR       (if needs_retrieval=False)
RETRIEVER      → EVALUATOR
EVALUATOR      → RETRIEVER       (if overall < 0.62 AND iter < max_iterations)
EVALUATOR      → GENERATOR       (if overall >= 0.62 OR iter >= max_iterations)
GENERATOR      → FACT_CHECKER
FACT_CHECKER   → END
```

**Routing functions:**
- `_route_after_query_analyzer`: branches on `state["needs_retrieval"]`
- `_route_after_evaluator`: branches on `evaluation["good_enough"]` and iteration guard

---

## 4. Existing Retrieval Pipeline

```
query / optimized_query / refined_query
    │
    ├── VectorRetriever (Chroma PersistentClient)
    │       └── DefaultEmbeddingFunction → cosine distance → score = 1/(1+dist)
    │           Fallback: in-memory cache + overlap_ratio
    │
    ├── TavilyWebRetriever (Tavily API)
    │       └── max_results=4, include_answer=False
    │           Graceful: returns [] if no API key
    │
    └── SQLiteRetriever (local SQLite)
            └── Full table scan + overlap_ratio scoring
                Demo data: kpi_metrics (quarterly revenue/margin)

Results → dedupe_by_key(content) → sort by score → top 10
```

**Source plan by query type:**

| Query Type | Default Sources |
|-----------|----------------|
| factual | vector, web |
| analytical | vector, sql, web |
| comparison | vector, sql, web |
| how-to | vector, web |

---

## 5. Existing Limitations

| # | Limitation | Impact |
|---|-----------|--------|
| L1 | Single query only — no decomposition for complex multi-part questions | Poor answers on comparison/analytical queries |
| L2 | No conversation memory — each query is stateless | Follow-up questions lose context |
| L3 | Sequential retrieval — sources queried one after another | Latency adds up (vector + web + SQL in series) |
| L4 | LLM-heavy evaluation — relevance scoring relies on keyword overlap only | Misses semantic similarity |
| L5 | No embedding-based similarity in evaluator | Authority/freshness are heuristic-only |
| L6 | No rate limiting on API endpoints | Vulnerable to abuse |
| L7 | No result caching | Same query repeats all LLM + retrieval calls |
| L8 | No structured logging | Debugging requires reading stdout |
| L9 | No API authentication | Open to unauthorized use |
| L10 | Freshness scoring is keyword-only ("2026", "2025") — no date parsing | Inaccurate for date-sensitive queries |

---

## 6. Security Issues

| # | Issue | Severity | Location |
|---|-------|----------|---------|
| S1 | No API key authentication on any endpoint | High | `src/api.py` |
| S2 | Raw SQL table scan: `f"SELECT * FROM {table}"` — table name from DB, but still dynamic | Medium | `src/retrievers/sql.py:53` |
| S3 | `_safe_arithmetic_eval` uses `ast.parse` but no size limit on recursion depth | Low | `src/graph/nodes.py:55` |
| S4 | Uploaded file content decoded without sanitization | Low | `src/ingest.py` |
| S5 | Exception swallowed silently in LLMAdapter and retrievers — hides errors | Low | `src/llm.py`, retrievers |
| S6 | No CORS policy configured | Medium | `src/api.py` |
| S7 | API keys read from environment — no vault integration | Low | `src/llm.py`, `src/retrievers/web.py` |

---

## 7. Scalability Issues

| # | Issue | Impact |
|---|-------|--------|
| SC1 | Single `AgenticRAGEngine` instance shared across all FastAPI requests | Thread contention |
| SC2 | SQLite with `check_same_thread=False` — not safe under high concurrency | Data corruption risk |
| SC3 | Chroma runs in-process — no horizontal scaling | Single-node bottleneck |
| SC4 | No connection pooling for LLM calls | Exhausts TCP connections under load |
| SC5 | Retrieval is sequential — latency = sum(all sources) | High P99 latency |
| SC6 | No async endpoints — FastAPI runs query handler in thread pool | Reduced concurrency |

---

## 8. Performance Bottlenecks

| # | Bottleneck | Typical Cost |
|---|-----------|-------------|
| P1 | Sequential retriever calls (vector + web + SQL) | 1.5–4 s per query |
| P2 | LLM call in QUERY_ANALYZER (optimization) | 0.3–0.8 s |
| P3 | LLM call in EVALUATOR (query refinement) | 0.3–0.8 s per iteration |
| P4 | LLM call in GENERATOR (synthesis) | 0.5–2 s |
| P5 | LLM call in FACT_CHECKER | 0.5–1.5 s |
| P6 | No caching — identical queries repeat all above | Full cost per duplicate |
| P7 | Chroma distance computation is synchronous | Blocks on large collections |

**Estimated total latency (with LLM, 1 iteration):** 3–8 seconds per query

---

## 9. Missing Production Features

| # | Feature | Priority |
|---|---------|---------|
| M1 | Query decomposition for complex questions | High |
| M2 | Conversation memory / session context | High |
| M3 | Parallel retrieval with asyncio | High |
| M4 | Hybrid evaluation (semantic + statistical) | High |
| M5 | Rate limiting (slowapi or middleware) | High |
| M6 | Result caching (Redis or in-memory TTL) | High |
| M7 | API key authentication (Bearer token) | High |
| M8 | Structured JSON logging (structlog / loguru) | Medium |
| M9 | Prometheus metrics endpoint | Medium |
| M10 | Batch query endpoint | Medium |
| M11 | Async FastAPI endpoints | Medium |
| M12 | Health checks for each retriever | Medium |
| M13 | Configurable thresholds via environment variables | Low |
| M14 | Document chunking strategy for large PDFs | Low |
| M15 | Source deduplication across sub-queries | Low |

---

## 10. Upgraded Architecture (Post Phases 1–5)

```
┌─────────────────────────────────────────────────────────────────────┐
│                      FastAPI / Streamlit                             │
│  POST /query (session_id)  POST /upload  GET /health  /metrics      │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                  AgenticRAGEngine.run(session_id)
                           │
                  ┌────────▼────────┐
                  │  Memory Manager │ ← retrieves conversation history
                  │  (In-mem/Redis) │
                  └────────┬────────┘
                           │ memory_context injected into state
                           ▼
              ┌────────────────────────────────┐
              │          LangGraph Graph        │
              │                                │
              │  START                         │
              │    │                           │
              │    ▼                           │
              │  QUERY_ANALYZER                │
              │    │                           │
              │    ├─(simple)──────────────►GENERATOR
              │    │                           │
              │    └─(complex)──────────────►DECOMPOSER
              │                               │    │
              │                    (sub-queries)    │
              │                               ▼    │
              │                           RETRIEVER (parallel)
              │                           ┌──┴──┐
              │                     vector│ web │sql  ← asyncio.gather
              │                           └──┬──┘
              │                              ▼
              │                          EVALUATOR (hybrid scoring)
              │                          │  semantic_sim * 0.4
              │                          │  completeness  * 0.3
              │                          │  freshness     * 0.2
              │                          │  authority     * 0.1
              │                              │
              │             ┌────────────────┴────────────────┐
              │         (good)                             (poor, iter<3)
              │             ▼                                  ▼
              │         GENERATOR                          RETRIEVER (loop)
              │             │
              │         FACT_CHECKER
              │             │
              │           END
              └────────────────────────────────┘
                           │
                  ┌────────▼────────┐
                  │  Memory Manager │ ← stores question + answer
                  └─────────────────┘
```

---

## 11. File Map (Post Upgrade)

```
src/
├── graph/
│   ├── state.py          ← added: sub_queries, memory_context, session_id, EvaluationScores
│   ├── nodes.py          ← modified: parallel retrieval, memory injection, hybrid eval call
│   ├── workflow.py       ← modified: added DECOMPOSER node + routing
│   └── decomposer.py     ← NEW: sub-query generator node
├── memory/
│   ├── __init__.py       ← NEW
│   ├── manager.py        ← NEW: MemoryManager with session store/retrieve
│   └── backends.py       ← NEW: InMemoryBackend, RedisBackend
├── evaluators/
│   ├── relevance.py      ← unchanged (still used as fallback)
│   ├── completeness.py   ← unchanged
│   └── hybrid.py         ← NEW: HybridEvaluator (semantic + completeness + freshness + authority)
└── ...
```
