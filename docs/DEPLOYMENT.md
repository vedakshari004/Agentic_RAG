# Deployment Guide

## Local Development

```bash
# 1. Clone and install
git clone <repo-url>
cd agentic-rag-engine
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env — add GROQ_API_KEY at minimum

# 3. Run Streamlit demo
streamlit run src/demo.py

# 4. Run API server (optional)
uvicorn src.api:app --reload --port 8000
```

## Docker (Recommended for Production)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000 8501
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t agentic-rag .
docker run -p 8000:8000 --env-file .env agentic-rag
```

## Environment Configurations

### Development
```env
APP_ENV=development
DEBUG=true
ENABLE_AUTH=false
ENABLE_CACHE=false
```

### Staging
```env
APP_ENV=staging
DEBUG=false
ENABLE_AUTH=true
ENABLE_CACHE=true
REDIS_URL=redis://redis:6379/0
```

### Production
```env
APP_ENV=production
DEBUG=false
ENABLE_AUTH=true
ENABLE_CACHE=true
REDIS_URL=redis://redis:6379/0
JWT_SECRET_KEY=<32-char-random>
RATE_LIMIT_PER_MINUTE=20
```

## Running the Benchmark

```bash
python -m evaluation.benchmark --dataset evaluation/sample_dataset.json --output results.json
```

## Health Check

```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

## Scaling

- **Single server**: uvicorn with multiple workers  
  `uvicorn src.api:app --workers 4 --host 0.0.0.0 --port 8000`
- **Redis**: Required for multi-worker caching and rate limiting
- **Chroma**: Replace with Chroma server for multi-process vector access
- **SQLite**: Replace with PostgreSQL for production structured data
