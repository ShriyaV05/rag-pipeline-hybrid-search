# Nexora Technologies — Engineering Guide

**Document ID:** ENG-STD-2026-09  
**Effective Date:** April 1, 2026  
**Owner:** Architecture & Platform Engineering  
**Target Audience:** Backend, Frontend, Data, and Infrastructure Engineers

## 1. Repository Structure and Branching Strategy

Nexora uses **trunk-based development** on GitHub Enterprise to keep integration cycles short and deployments predictable.

- **Protected Branch:** `main` is always deployable. Direct pushes to `main` are blocked.
- **Short-Lived Branches:** Create branches using the pattern `<type>/<ticket-id>-<short-description>`, for example `feat/NEX-412-hybrid-search` or `fix/NEX-508-timeout-retry`.
- **Branch Lifespan:** Branches should be merged within **3 business days**. Large initiatives must use feature flags (LaunchDarkly) rather than long-running branches.
- **Commit Messages:** Follow Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).

## 2. Pull Requests and Code Review Standards

Every change reaching `main` requires a peer-reviewed Pull Request (PR).

- **PR Size Target:** Keep PRs under **400 changed lines** (excluding generated migrations or lockfiles). Larger refactors must be split into stacked PRs.
- **Approvals Required:** Minimum **1 approval** for standard services; minimum **2 approvals** (including a CODEOWNER) for billing, authentication, database migration, and Terraform modules.
- **Review SLA:** Reviewers should provide initial feedback within **1 business day** (24 hours for `SEV-1` hotfixes, targeted within 30 minutes).
- **CI Gates:** All checks must pass before merge — unit tests, type checks (`mypy`), linter (`ruff`), security scan (`trivy` / `gitleaks`), and minimum **80% line coverage** on newly added code.

### 2.1 Code Review Checklist

Before approving a PR, verify:

1. Are edge cases, timeouts, and error paths handled explicitly?
2. Are database queries parameterized to prevent SQL injection?
3. Are secrets or PII excluded from logs and trace attributes?
4. Do schema migrations stay **backward-compatible** (expand-and-contract pattern) so zero-downtime rollbacks remain safe?
5. Are public API changes reflected in OpenAPI specs and `api_documentation.md`?

## 3. Coding Standards and Architecture

### 3.1 Python Services

- **Runtime:** Python **3.12+** across all new microservices and data pipelines.
- **Formatting & Linting:** `ruff format` and `ruff check` with line length **88 characters**.
- **Type Hints:** Strict typing on all public functions and dataclasses; verified with `mypy --strict`.
- **Structured Logging:** Emit JSON logs with `timestamp`, `level`, `service`, `trace_id`, and `event`. Never use `print()` in production services.

Example structured log setup:

```python
import logging
import json

def log_event(logger: logging.Logger, event: str, **fields: object) -> None:
    # Structured JSON makes logs queryable in OpenSearch and Grafana Loki
    payload = {"event": event, **fields}
    logger.info(json.dumps(payload))
```

### 3.2 Database Migrations

- Use **Alembic** (Python) or **Flyway** (JVM) for versioned schema migrations.
- Never modify an already-applied migration file.
- For large tables (> 10 million rows), create indexes concurrently (`CREATE INDEX CONCURRENTLY`) to avoid write locks.
- Set `statement_timeout = '5s'` on application connection pools so runaway queries cannot exhaust database connections.

## 4. Testing Pyramid and Reliability Targets

Nexora follows a balanced testing pyramid:

- **Unit Tests (~70%):** Fast, isolated, mocked I/O. Entire unit suite must run in under **2 minutes** locally.
- **Integration Tests (~20%):** Real PostgreSQL/Redis containers via Testcontainers to validate SQL queries, migrations, and caching behavior.
- **End-to-End Tests (~10%):** Critical user flows (auth, billing, core search) executed against staging before production promotion.

### 4.1 Service Level Objectives (SLOs)

| Service Tier | Availability SLO | p95 Latency Target | Error Budget (30d) |
| --- | --- | --- | --- |
| **Tier 0 (Auth, Payments, Public API)** | 99.95% | < 200 ms | 21.6 minutes |
| **Tier 1 (Search, Ingestion, Dashboards)** | 99.90% | < 500 ms | 43.2 minutes |
| **Tier 2 (Internal Admin, Batch Jobs)** | 99.50% | < 2,000 ms | 3.6 hours |

If a service exhausts **100% of its 30-day error budget**, feature deployments freeze until reliability work restores stability.

## 5. Deployment and On-Call Operations

- **CI/CD Pipeline:** GitHub Actions builds container images, signs them with Sigstore Cosign, and deploys via Argo CD to EKS.
- **Deployment Windows:** Standard production deployments occur Monday through Thursday, 9:00 AM – 4:00 PM UTC. Friday deployments require Director approval unless mitigating an active incident.
- **Rollout Strategy:** Canary deployments shift **10% -> 50% -> 100%** of traffic with a **10-minute bake time** at each stage. Automatic rollback triggers if the 5xx error rate exceeds **1.0%** for 3 consecutive minutes.
- **On-Call Rotation:** Primary and secondary engineers rotate weekly (Monday 10:00 AM UTC handoff). On-call engineers must acknowledge PagerDuty alerts within **15 minutes** for Tier-0 services and receive a **$400/week** on-call stipend.

## 6. Observability and Runbooks

Every production service must expose:

- `/healthz` (liveness probe) and `/readyz` (readiness probe checking DB/cache connectivity)
- Prometheus `/metrics` endpoint tracking RED metrics (**Rate, Errors, Duration**)
- OpenTelemetry distributed traces exported to Tempo

A service is not approved for production launch without a linked runbook documenting common failure modes, dashboard links, rollback commands, and escalation contacts.
