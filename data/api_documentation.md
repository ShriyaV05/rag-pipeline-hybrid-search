# Nexora Technologies — Core API Documentation

**API Version:** `v2`  
**Base URL (Production):** `https://api.nexoratech.example/v2`  
**Base URL (Sandbox):** `https://sandbox.api.nexoratech.example/v2`  
**Last Updated:** May 15, 2026

## 1. Authentication

All API requests must be sent over **HTTPS (TLS 1.3)** and include a valid Bearer API key or OAuth 2.0 access token in the `Authorization` header.

```bash
# Example authenticated request using curl
curl -X GET "https://api.nexoratech.example/v2/documents" \
  -H "Authorization: Bearer nx_live_9f8a7c6b5d4e3f2a" \
  -H "Accept: application/json"
```

- **Key Prefixes:** Production keys begin with `nx_live_`; sandbox keys begin with `nx_test_`.
- **Scopes:** Issue least-privilege keys using scopes such as `documents:read`, `documents:write`, `search:query`, and `admin:keys`.
- **Key Rotation:** API keys can be rotated with zero downtime via the dashboard. Deprecated keys remain active for a **24-hour grace period** unless revoked immediately.
- **Missing or Invalid Key:** Returns `401 Unauthorized` with error code `auth_invalid_token`.

## 2. Rate Limits and Quotas

Rate limits are enforced per API key using a sliding-window counter and reported in HTTP response headers.

| Plan Tier | Requests / Minute | Burst Limit (10s) | Max Payload Size | Daily Token/Search Quota |
| --- | --- | --- | --- | --- |
| **Free / Sandbox** | 60 req/min | 15 req | 2 MB | 1,000 queries/day |
| **Starter** | 300 req/min | 60 req | 10 MB | 25,000 queries/day |
| **Growth** | 1,200 req/min | 200 req | 25 MB | 250,000 queries/day |
| **Enterprise** | 5,000 req/min (custom) | 1,000 req | 100 MB | Custom SLA |

### 2.1 Rate Limit Headers

Every response includes:

- `X-RateLimit-Limit`: Maximum requests allowed per minute
- `X-RateLimit-Remaining`: Remaining requests in the current window
- `X-RateLimit-Reset`: Unix epoch timestamp when the window resets
- `Retry-After`: Seconds to wait before retrying (included only on `429 Too Many Requests`)

Clients should implement **exponential backoff with jitter** starting at 500 ms, capped at 30 seconds, for up to **5 retry attempts**.

## 3. Core Endpoints

### 3.1 Upload Document — `POST /v2/documents`

Uploads and queues a document for ingestion and indexing. Supported formats: Markdown (`.md`), plain text (`.txt`), and PDF (`.pdf`).

**Request Headers:**
- `Authorization: Bearer <token>` (requires `documents:write`)
- `Idempotency-Key: <uuid>` (recommended; cached for **24 hours**)

**Example Request (`application/json`):**

```json
{
  "title": "Q2 Onboarding Checklist",
  "source_type": "markdown",
  "collection": "internal-wiki",
  "content": "# Q2 Onboarding\n\nComplete security training within 7 days.",
  "metadata": {
    "department": "people-ops",
    "version": "2.1"
  }
}
```

**Response (`202 Accepted`):**

```json
{
  "document_id": "doc_01J9XK2M8Q",
  "status": "queued",
  "estimated_ready_seconds": 12
}
```

### 3.2 List Documents — `GET /v2/documents`

Returns paginated documents visible to the caller's workspace.

**Query Parameters:**
- `collection` (optional string): Filter by collection name.
- `limit` (optional integer, default `25`, max `100`): Number of items per page.
- `cursor` (optional string): Opaque cursor from `next_cursor` for keyset pagination.

### 3.3 Hybrid Search — `POST /v2/search`

Executes keyword + semantic retrieval and returns ranked chunks with relevance scores and source metadata.

**Example Request:**

```json
{
  "query": "What is the meal reimbursement limit for dinner in London?",
  "collection": "internal-wiki",
  "top_k": 5,
  "mode": "hybrid",
  "filters": {
    "department": "finance"
  }
}
```

**Response (`200 OK`):**

```json
{
  "query_id": "qry_84ab12cd",
  "latency_ms": 142,
  "results": [
    {
      "chunk_id": "reimbursement_0003",
      "source_file": "reimbursement.md",
      "section_title": "Meal and Entertainment Limits > Individual Business Travel Meals",
      "score": 0.91,
      "snippet": "Dinner: Up to $50 (Tier 1 cities: $65)..."
    }
  ]
}
```

### 3.4 Delete Document — `DELETE /v2/documents/{document_id}`

Soft-deletes a document immediately (excluded from search results within **5 seconds**) and schedules permanent removal from vector and keyword indexes within **24 hours**. Returns `204 No Content`.

## 4. Webhooks

Nexora sends signed HTTP `POST` webhooks for asynchronous lifecycle events:

- `document.indexed` — Fired when chunking and embedding complete
- `document.failed` — Fired if parsing fails (includes `error_code` and `reason`)
- `document.deleted` — Fired after permanent purge

### 4.1 Verifying Webhook Signatures

Every webhook includes `X-Nexora-Signature: t=<unix_ts>,v1=<hmac_sha256_hex>`. Compute `HMAC-SHA256(webhook_secret, f"{t}.{raw_body}")` using constant-time comparison (`hmac.compare_digest`). Reject deliveries whose timestamp differs from current server time by more than **300 seconds (5 minutes)** to prevent replay attacks.

Webhook delivery retries up to **6 times** over **24 hours** if your endpoint does not return a `2xx` status within **10 seconds**.

## 5. Error Handling

All errors return a consistent JSON envelope:

```json
{
  "error": {
    "code": "rate_limit_exceeded",
    "message": "Rate limit of 300 requests/minute exceeded.",
    "request_id": "req_7f3a12bc90"
  }
}
```

| HTTP Status | Error Code | Meaning & Resolution |
| --- | --- | --- |
| `400` | `invalid_request` | Malformed JSON or unsupported field value. Inspect `message`. |
| `401` | `auth_invalid_token` | Missing, expired, or revoked Bearer token. |
| `403` | `insufficient_scope` | Token lacks required scope for this endpoint. |
| `404` | `resource_not_found` | Document or collection ID does not exist in workspace. |
| `413` | `payload_too_large` | Request body exceeds plan tier maximum payload size. |
| `429` | `rate_limit_exceeded` | Too many requests; honor `Retry-After` header. |
| `500` | `internal_error` | Unexpected server error; retry with exponential backoff and share `request_id` with support. |
| `503` | `service_unavailable` | Temporary maintenance or downstream degradation. |
