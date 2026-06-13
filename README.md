# 🧠 Agentic RAG Engine

> Production-grade Agentic Retrieval-Augmented Generation platform built with
> LangGraph, FastAPI, and Streamlit. Upload documents, ask questions, get
> grounded answers with citations — powered by free LLMs (Groq / Gemini) or OpenAI.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0-green.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-teal.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.49-red.svg)](https://streamlit.io)
[![Tests](https://img.shields.io/badge/Tests-37%20passing-brightgreen.svg)](#-testing)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

1. [What is this?](#-what-is-this)
2. [Architecture](#-architecture)
3. [Prerequisites](#-prerequisites)
4. [Installation](#-installation)
5. [API Keys Setup](#-api-keys-setup)
6. [Running the App](#-running-the-app)
7. [Using the UI](#-using-the-ui)
8. [REST API Reference](#-rest-api-reference)
9. [Retrieval Sources](#-retrieval-sources)
10. [Project Structure](#-project-structure)
11. [Testing](#-testing)
12. [Troubleshooting](#-troubleshooting)

---

## 💡 What is this?

Traditional RAG always retrieves and always trusts what it retrieves.
**Agentic RAG** is smarter:

| Capability | Description |
|-----------|-------------|
| 🔎 Query Analysis | Decides if retrieval is even needed; skips it for greetings and math |
| ✂️ Query Decomposition | Splits complex questions into focused sub-queries |
| 📡 Parallel Retrieval | Queries vector DB + web + SQL simultaneously |
| ⚖️ Hybrid Evaluation | Scores results on semantic similarity, completeness, freshness, authority |
| 🔄 Iterative Refinement | Re-queries up to 3× if quality is poor |
| ✍️ Grounded Generation | Answer includes [1][2] citation markers |
| 🔬 Fact Checking | Validates every claim against retrieved evidence |
| 🧠 Conversation Memory | Follow-up questions remember previous context |
| 🗄️ NL→SQL | Natural language questions run real SQL against your CSV data |

---

## 🏗️ Architecture

```
User Question
      │
      ▼
QUERY_ANALYZER ──(simple)──────────────────────► GENERATOR
      │                                               │
      └──(complex: comparison / analytical)           │
                  │                                   │
                  ▼                                   │
            DECOMPOSER                                │
         (splits into sub-queries)                    │
                  │                                   │
                  ▼                                   │
            RETRIEVER  ◄──────────────────────────────┘
         ┌─────┬──────┬──────┐
       vector  web   sql    ...   ← all in parallel (ThreadPoolExecutor)
         └─────┴──────┴──────┘
                  │
                  ▼
            EVALUATOR
      (semantic · completeness · freshness · authority)
                  │
      ┌───────────┴───────────┐
  (score ≥ 0.62)        (score < 0.62, iter < 3)
      ▼                       ▼
  GENERATOR              RETRIEVER  (loop back)
      │
  FACT_CHECKER
      │
  FINAL ANSWER + CITATIONS
```

---

## 🔧 Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.11+ | [Download](https://python.org/downloads) |
| pip | latest | Comes with Python |
| Git | any | For cloning |

**No Docker required. No database servers required. Everything runs locally.**

---

## 📥 Installation

```bash
# 1. Clone the repository
git clone https://github.com/AnanthpaV/Agentic_RAG.git
cd Agentic_RAG

# 2. (Recommended) Create a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Fix bcrypt compatibility (required)
pip install bcrypt==4.0.1
```

---

## 🔑 API Keys Setup

### Step 1 — Copy the environment template
```bash
cp .env.example .env
```
On Windows:
```powershell
copy .env.example .env
```

### Step 2 — Open `.env` in any text editor and fill in your keys

#### LLM Provider (pick ONE — all free options available)

**Option A — Groq (Recommended: fastest, completely free)**
1. Go to [console.groq.com](https://console.groq.com)
2. Sign in with Google → API Keys → Create API Key
3. Copy the key (starts with `gsk_`)
```env
GROQ_API_KEY=gsk_your_key_here
```

**Option B — Google Gemini (Free)**
1. Go to [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2. Sign in → Create API Key → copy (starts with `AIzaSy`)
```env
GEMINI_API_KEY=AIzaSy_your_key_here
```

**Option C — OpenAI (Paid)**
1. Go to [platform.openai.com/api-keys](https://platform.openai.com/api-keys)
2. Create key → add billing credits
```env
OPENAI_API_KEY=sk-proj-your_key_here
OPENAI_MODEL=gpt-4o-mini
```

> **Priority:** The system auto-detects: `GROQ → GEMINI → OPENAI`

#### Web Search (Optional but recommended — free tier)
1. Go to [tavily.com](https://tavily.com) → Sign up → API Keys
2. Copy key (starts with `tvly-`)
```env
TAVILY_API_KEY=tvly-your_key_here
```

### Step 3 — Test your connection
```bash
python diagnose.py
```
Expected output:
```
Provider: groq
Model   : llama-3.1-8b-instant
Testing text response...  OK: WORKING
Testing JSON response...  OK: {'status': 'ok'}
GROQ connection is WORKING correctly.
```

---

## 🚀 Running the App

### Streamlit Demo UI (recommended for most users)
```bash
streamlit run src/demo.py
```
Opens automatically at **http://localhost:8501**

### REST API Server (for developers / integrations)
```bash
uvicorn src.api:app --reload --port 8000
```
- API: **http://localhost:8000**
- Interactive docs: **http://localhost:8000/docs**

### Running both at the same time
Open two terminals:
```bash
# Terminal 1 — API
uvicorn src.api:app --reload --port 8000

# Terminal 2 — UI
streamlit run src/demo.py
```

---

## 🖥️ Using the UI

### 1. Home Page
The app opens to a landing page. Click **"Start Chatting"** to begin.

### 2. Upload Documents (PDF / TXT / MD)
1. Click **"📁 Documents"** in the left sidebar
2. Select the **"📄 Vector Documents"** tab
3. Drag & drop or browse for PDF, TXT, or MD files
4. Adjust chunk size if needed (default 1000 chars works well)
5. Click **"📥 Index Selected Files"**
6. Wait for the progress bar to complete

### 3. Upload CSV / Structured Data
1. Click **"📁 Documents"** → **"🗄️ SQL / CSV Data"** tab
2. Upload any `.csv` file
3. Give it a meaningful table name (e.g. `sales_data`, `customers`)
4. Click **"📥 Import CSV to SQL"**
5. Preview the table — all rows are imported

### 4. Ask Questions
1. Click **"💬 Chat"** in the sidebar
2. Make sure the sources you want are ticked in **Select Sources**
3. Type your question and press Enter

**Example questions after uploading documents:**
- *"Summarize the uploaded document"*
- *"What is the main conclusion?"*
- *"Explain the proposed method"*

**Example questions after uploading a CSV:**
- *"How many customers are from UAE?"*
- *"What is the total revenue in Q1?"*
- *"Show me the top 5 products by sales"*
- *"What is the average score in the dataset?"*

### 5. New Chat
Click **"＋ New Chat"** in the sidebar to start a fresh conversation.
Previous chats are saved in the sidebar history.

### 6. Analytics
Click **"📊 Analytics"** to see:
- Confidence trend chart
- Source distribution donut
- Latency per query
- Full query log

---

## 🌐 REST API Reference

### Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does face recognition work?",
    "sources": ["vector", "web", "sql"],
    "max_iterations": 3,
    "session_id": "my-session"
  }'
```

### Streaming (Server-Sent Events)
```bash
curl -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain LangGraph", "sources": ["vector", "web"]}'
```

### Upload Documents
```bash
curl -X POST http://localhost:8000/upload \
  -F "files=@my_document.pdf"
```

### Authentication (when ENABLE_AUTH=true)
```bash
# Register
curl -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username": "alice", "password": "password123"}'

# Login → get tokens
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "alice", "password": "password123"}'
```

### Monitoring
```bash
curl http://localhost:8000/health    # {"status":"ok"}
curl http://localhost:8000/metrics   # performance stats
curl http://localhost:8000/sources   # retriever availability
```

---

## 📡 Retrieval Sources

| Source | Requires | Install extra? | What it searches |
|--------|---------|---------------|-----------------|
| `vector` | Nothing | No | Your uploaded PDF/TXT/MD files via ChromaDB |
| `web` | `TAVILY_API_KEY` | No | Live web search via Tavily |
| `sql` | Nothing | No | Your uploaded CSV files via SQLite (NL→SQL) |
| `github` | `GITHUB_TOKEN` | `pip install PyGithub` | GitHub repos, code, issues |
| `youtube` | `YOUTUBE_API_KEY` | `pip install youtube-transcript-api` | YouTube video transcripts |
| `notion` | `NOTION_API_KEY` | `pip install notion-client` | Notion pages and databases |
| `gdrive` | `GOOGLE_SERVICE_ACCOUNT_JSON` | `pip install google-api-python-client` | Google Drive documents |
| `local` | `LOCAL_FOLDERS=path` | No | Files from any local folder |

---

## 📁 Project Structure

```
Agentic_RAG/
│
├── src/                          # All application source code
│   ├── demo.py                   # Streamlit UI (4 pages: Home, Chat, Documents, Analytics)
│   ├── api.py                    # FastAPI REST API (12 endpoints)
│   ├── llm.py                    # LLM adapter — Groq / Gemini / OpenAI auto-detection
│   ├── ingest.py                 # Document text extraction + smart chunking
│   ├── config.py                 # Central configuration management
│   ├── security.py               # Rate limiting, injection detection, sanitization
│   ├── cache.py                  # Query result caching (Redis + in-memory)
│   │
│   ├── graph/                    # LangGraph pipeline
│   │   ├── state.py              # TypedDict state definition
│   │   ├── nodes.py              # 5 node implementations
│   │   ├── workflow.py           # Graph builder + AgenticRAGEngine
│   │   └── decomposer.py         # Sub-query decomposition node
│   │
│   ├── retrievers/               # Data source connectors
│   │   ├── base.py               # BaseRetriever interface + RetrieverRegistry
│   │   ├── vector.py             # ChromaDB vector search
│   │   ├── web.py                # Tavily web search
│   │   ├── sql.py                # SQLite + NL→SQL (LLM-generated queries)
│   │   ├── github.py             # GitHub API
│   │   ├── youtube.py            # YouTube transcripts
│   │   ├── notion.py             # Notion pages
│   │   ├── gdrive.py             # Google Drive
│   │   └── local_folder.py       # Local file system
│   │
│   ├── evaluators/               # Quality scoring
│   │   ├── hybrid.py             # Hybrid evaluator (semantic+completeness+freshness+authority)
│   │   ├── relevance.py          # Keyword overlap relevance
│   │   └── completeness.py       # Coverage + depth scoring
│   │
│   ├── memory/                   # Conversation memory
│   │   ├── manager.py            # MemoryManager
│   │   └── backends.py           # InMemory + Redis backends
│   │
│   ├── auth/                     # JWT authentication
│   │   ├── service.py            # Register, login, token management
│   │   ├── models.py             # User model + SQLite store
│   │   └── dependencies.py       # FastAPI auth dependencies
│   │
│   ├── observability/            # Monitoring
│   │   ├── metrics.py            # In-memory metrics store
│   │   └── tracer.py             # Structured logging + LangSmith
│   │
│   └── utils/
│       └── text.py               # Tokenization, keyword extraction, overlap scoring
│
├── evaluation/                   # RAGAS-style evaluation framework
│   ├── ragas_eval.py             # Faithfulness, Precision, Recall, Relevancy metrics
│   ├── benchmark.py              # Automated benchmark runner
│   └── sample_dataset.json       # Sample evaluation questions
│
├── tests/                        # Test suite (37 tests)
│   ├── test_workflow.py          # Core pipeline tests
│   ├── test_phases.py            # Phase 2-5 feature tests
│   ├── test_auth.py              # Authentication tests
│   └── test_retrievers_advanced.py # Retriever interface tests
│
├── docs/                         # Extended documentation
│   ├── ARCHITECTURE_REVIEW.md    # Full system audit + diagrams
│   ├── DEPLOYMENT.md             # Docker + production deployment
│   ├── FEATURES.md               # Complete feature reference
│   └── ROADMAP.md                # Future phases (17-20)
│
├── data/                         # Auto-created on first run
│   ├── chroma/                   # ChromaDB vector store (persisted)
│   └── structured.db             # SQLite database (persisted)
│
├── .env.example                  # Environment variable template ← START HERE
├── .env                          # Your actual keys (never committed to git)
├── diagnose.py                   # LLM connection test script
├── requirements.txt              # Python dependencies
├── SECURITY.md                   # Security policy
└── README.md                     # This file
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test files
pytest tests/test_workflow.py -v      # Core pipeline
pytest tests/test_phases.py -v        # Features (memory, parallel, hybrid eval)
pytest tests/test_auth.py -v          # Authentication
pytest tests/test_retrievers_advanced.py -v  # Retrievers

# Run the RAGAS benchmark
python -m evaluation.benchmark
```

---

## 🔧 Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| Answer shows raw text like `"Based on retrieved evidence [1]..."` | LLM not connected | Run `python diagnose.py` to see the exact error |
| `Provider: none` in diagnose | No API key set | Add `GROQ_API_KEY` to your `.env` file |
| Groq `Error 429` | Free rate limit hit | Wait 60 seconds and retry |
| Gemini `API key not valid` | Wrong key format | Key must start with `AIzaSy` — get from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| OpenAI `insufficient_quota` | No credits | Add credits at [platform.openai.com/billing](https://platform.openai.com/billing) |
| `ModuleNotFoundError: chromadb` | Missing package | `pip install chromadb>=0.5.0` |
| `bcrypt` hash error | Version conflict | `pip install bcrypt==4.0.1` |
| Documents tab shows empty | Session restarted | Documents ARE indexed — tab now auto-loads from ChromaDB on restart |
| SQL questions not answering correctly | Wrong column searched | Make sure column names are descriptive; include column name in question |
| Sidebar close button missing | CSS conflict | Hard-refresh browser (Ctrl+Shift+R) |
| `needs_retrieval: false` on document questions | Query too short | Ask a longer, more specific question |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make your changes and add tests
4. Run the test suite: `pytest tests/ -v`
5. Commit: `git commit -m "feat: description"`
6. Push and open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Inukollu Anantha Prakash Reddy**
- GitHub: [@AnanthpaV](https://github.com/AnanthpaV)

---

*Built with LangGraph · FastAPI · Streamlit · ChromaDB · Groq · Tavily*
