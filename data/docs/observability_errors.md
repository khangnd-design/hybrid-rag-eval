# Incident Response & Error Code Reference

## Service Error Codes
All internal APIs return structured error payloads with an `error_code`, `message`, and `request_id`.

### ERR_DB_POOL_EXHAUSTED
- **HTTP Status:** `503 Service Unavailable`
- **Cause:** All SQLAlchemy pool connections (`pool_size + max_overflow`) are occupied and `pool_timeout` (30s) expired.
- **Immediate Action:** Check PgBouncer active clients and look for long-running queries in `pg_stat_activity`. Verify no endpoint is holding a DB session open while awaiting an external HTTP call.

### ERR_UPSTREAM_TIMEOUT
- **HTTP Status:** `504 Gateway Timeout`
- **Cause:** An upstream dependency exceeded the 10-second `read` timeout in `httpx.AsyncClient`.
- **Immediate Action:** Inspect distributed traces filtered by `X-Request-ID`. Enable circuit breaker fallback if error rate exceeds 5% over 2 minutes.

### ERR_TOKEN_EXPIRED
- **HTTP Status:** `401 Unauthorized`
- **Cause:** JWT access token exceeded its 15-minute TTL (`JWT_ACCESS_TTL_MIN=15`).
- **Immediate Action:** Client must call `POST /auth/refresh` using the HTTP-only refresh cookie. Never auto-retry with the same expired access token.

## Alerting Thresholds
Pages to on-call engineers trigger under three conditions:
1. 5xx error rate exceeds `1.0%` for 5 consecutive minutes.
2. p95 latency on core endpoints exceeds `800ms` for 10 minutes.
3. Pod OOMKilled events occur more than twice within 15 minutes.
