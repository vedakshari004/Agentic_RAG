# Roadmap

## Completed (Phases 1–16)

- [x] Adaptive LangGraph pipeline (query → retrieve → evaluate → generate → fact-check)
- [x] Multi-source retrieval (vector, web, SQL)
- [x] Query decomposition for complex questions
- [x] Conversation memory (in-memory + Redis)
- [x] Parallel retrieval with fault isolation
- [x] Hybrid evaluation engine (semantic + statistical)
- [x] JWT authentication with refresh tokens
- [x] Multi-user vector namespace isolation
- [x] SSE streaming responses
- [x] Observability (metrics, structured logging, LangSmith)
- [x] Extended retriever sources (GitHub, YouTube, Notion, Drive, Local)
- [x] RAGAS evaluation framework
- [x] Production configuration management
- [x] Security hardening (rate limiting, injection detection, MIME validation)
- [x] Query result caching (Redis + in-memory)
- [x] Comprehensive test suite
- [x] Full documentation

## Near-term (Phase 17–20)

- [ ] **Phase 17 — Document Chunking**  
  Smart chunking strategies: sliding window, sentence boundary, semantic chunking.
  Chunk overlap control. Re-ranking after retrieval.

- [ ] **Phase 18 — Re-ranking**  
  Cross-encoder re-ranking of retrieved docs before generation.
  Cohere Rerank or BGE-Reranker integration.

- [ ] **Phase 19 — Agent Tools**  
  Give the generator access to tools: calculator, code executor, web browser.
  ReAct-style tool use within LangGraph.

- [ ] **Phase 20 — Multi-modal**  
  Image understanding for uploaded PDFs with diagrams.
  Table extraction and structured data parsing.

## Medium-term

- [ ] **GraphRAG** — Build knowledge graph from documents; query over entity relationships.
- [ ] **Feedback Loop** — Thumbs up/down on answers feeds back into retrieval scoring.
- [ ] **Fine-tuning** — Use collected Q&A pairs to fine-tune a local model (Llama 3).
- [ ] **Multi-agent** — Specialist sub-agents for different document types.
- [ ] **Vector DB upgrade** — Migrate to Qdrant or Weaviate for production scale.

## Long-term

- [ ] **On-premise deployment** — Full offline mode with local LLM (Ollama).
- [ ] **Compliance** — GDPR data deletion, SOC 2 controls, audit logging.
- [ ] **Enterprise connectors** — Salesforce, Jira, Confluence, ServiceNow.
- [ ] **Real-time indexing** — Watch folders/URLs and auto-index on change.
