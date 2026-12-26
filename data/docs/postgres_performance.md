# PostgreSQL Performance & Connection Pooling

## SQLAlchemy Connection Pool
All Python services connect to PostgreSQL 16 via SQLAlchemy 2.0 async engine (`asyncpg`).
Standard pool parameters per worker process:
- `pool_size=10`
- `max_overflow=10`
- `pool_timeout=30` (seconds)
- `pool_recycle=1800` (30 minutes to prevent stale connections behind load balancers)
- `pool_pre_ping=True`

Total maximum connections from a single container with 4 workers can reach `(10 + 10) * 4 = 80`. Always route connections through PgBouncer in transaction pooling mode when running more than 3 replicas.

## Indexing Guidelines
Composite B-tree indexes must order columns by equality predicates first, followed by range predicates (for example, `(tenant_id, status, created_at DESC)`).
Use `CREATE INDEX CONCURRENTLY` in production migrations to avoid taking an `ACCESS EXCLUSIVE` lock on active tables. Note that `CONCURRENTLY` cannot run inside a transaction block.

## Deadlocks & Lock Timeouts
Set `lock_timeout = '5s'` and `statement_timeout = '15s'` on application roles so runaway queries cannot block deployments.
Deadlocks surface as PostgreSQL error code `40P01` (`deadlock_detected`). Application code should retry idempotent transactions up to 3 times with exponential backoff starting at 100ms when encountering `40P01`.
