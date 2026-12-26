# Docker & Production Deployment Runbook

## Multi-Stage Container Builds
All Python services use multi-stage Dockerfiles based on `python:3.11-slim`.
Stage 1 (`builder`) installs build dependencies and compiles wheels into `/opt/venv`.
Stage 2 (`runtime`) copies only `/opt/venv` and application source code, running as a non-root user `appuser` (UID `10001`). Images must not contain compilers (`gcc`), `.env` files, or `.git` directories.

## Health Checks & Graceful Shutdown
Every service exposes two probes:
- `GET /health/live`: Liveness probe. Must return HTTP `200` within 100ms without querying external databases.
- `GET /health/ready`: Readiness probe. Verifies PostgreSQL connectivity (`SELECT 1`) and Redis `PING`. Returns HTTP `503` during startup or graceful drain.

On `SIGTERM`, the container stops accepting new traffic, allows in-flight requests up to `GRACEFUL_SHUTDOWN_SEC=25` to finish, and closes database pools cleanly.

## Environment & Secret Management
Secrets (API keys, DB passwords, JWT signing keys) are never baked into Docker images.
In staging and production, secrets are injected at runtime via AWS Secrets Manager mounted as environment variables. Local development uses `.env` files excluded by `.gitignore`.
