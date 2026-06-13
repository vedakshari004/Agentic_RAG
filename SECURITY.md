# Security Policy

## Implemented Protections (Phase 13)

### Rate Limiting
- 30 requests/minute per IP (configurable via `RATE_LIMIT_PER_MINUTE`)
- Sliding window algorithm
- Returns `HTTP 429` with `Retry-After` header

### File Upload Validation
- Allowed extensions: `.pdf`, `.txt`, `.md` only
- MIME type validation
- File size limit: 20 MB (configurable via `MAX_UPLOAD_MB`)
- Content extracted server-side; raw files not stored

### Prompt Injection Detection
Requests are scanned for patterns like:
- "ignore previous instructions"
- "act as DAN / unrestricted AI"
- Fake role injection (`<system>`, `###System`)
- Returns `HTTP 400` if detected

### SQL Injection Protection
- Query inputs scanned for SQL patterns (`DROP`, `UNION SELECT`, comment syntax)
- SQLite retriever uses parameterised queries for table names from schema only
- Returns `HTTP 400` if detected

### Input Sanitization
- Control characters stripped from all user inputs
- Questions truncated at 2000 characters
- Filenames sanitised before storage

### Secret Masking
- API keys masked in logs: `sk-proj-ABC...XYZ`
- `.env` excluded from git via `.gitignore`
- No secrets in error responses

### Authentication (optional, Phase 6)
- Enable with `ENABLE_AUTH=true`
- JWT Bearer tokens (HS256)
- bcrypt password hashing (cost factor 12)
- Refresh token rotation on every use
- Logout revokes tokens immediately

## Reporting Vulnerabilities

Please open a private GitHub issue or email the maintainer directly.
Do not disclose security vulnerabilities publicly.

## Production Checklist

- [ ] `JWT_SECRET_KEY` set to a cryptographically random 32+ char string
- [ ] `ENABLE_AUTH=true`
- [ ] `APP_ENV=production`
- [ ] `DEBUG=false`
- [ ] HTTPS enforced (nginx/cloudflare in front)
- [ ] Redis for rate limiting (multi-process safe)
- [ ] Regular dependency updates (`pip audit`)
