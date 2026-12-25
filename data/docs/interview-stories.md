---
doc_id: interview-stories
title: Interview stories — Alex Chen
uri: data/docs/interview-stories.md
candidate_id: candidate-alex-chen
doc_type: interview_stories
source_updated_at: 2026-11-01
---

# Interview stories

STAR-style stories and projects Alex Chen should mention in interviews. Stories are frozen as of 2026-11-01. They are not a calendar of upcoming interviews and do not include recruiter feedback or scores.

## How to use these stories

Pick **two or three** per interview, matched to the role family:

- Backend interviews: latency, oversell, billing idempotency, cost/cache.
- Platform interviews: golden path, observability paved road, Kubernetes/EKS.
- ML infra interviews: GPU job queue, docs RAG prototype, honest limits.

Numbers below are the same as in `experience.md` and `resume.md`. Do not inflate them at retrieval time.

---

## Story: Place-order latency (LumenStack)

### Situation

Retail merchants on LumenStack’s order API were seeing slow checkouts. Place-order **p95 was about 800 ms**. The path still lived mostly in a Django monolith talking to PostgreSQL without the right indexes, and clients retried, which made things worse.

### Task

Alex owned the order HTTP surface and needed to make checkout fast and safe under retries without a multi-year rewrite.

### Action

- Measured with logs and database `EXPLAIN`; found missing indexes on merchant + created_at and extra round-trips.
- Added **Redis idempotency keys** so retries did not double-apply inventory holds.
- Split high-QPS reads toward a **FastAPI** read path while writes stayed explicit.
- Added a Grafana panel for p95/p99 rather than averaging latency.

### Result

Place-order **p95 dropped to about 180 ms**. Retry storms stopped creating duplicate holds. This is the default “tell me about a performance win” story.

### Keywords to trigger

latency, p95, PostgreSQL, indexes, Redis, idempotency, FastAPI, Django monolith.

---

## Story: Inventory oversell (LumenStack)

### Situation

Concurrent checkouts could reserve the same SKU twice. Pages were weekly.

### Task

Prevent oversell without locking the entire catalog.

### Action

- Reservation/release service with **PostgreSQL row locks** on SKU rows.
- Short **Redis TTL** as a hint cache to shed repeat reads.
- Structured logs for reservation failures.

### Result

Oversell incidents on that path became **rare**; none in Alex’s last two quarters on the squad. Good concurrency / data-integrity story.

### Keywords

concurrency, locks, inventory, Redis cache, PostgreSQL.

---

## Story: Duplicate invoices (HarborCloud)

### Situation

Usage events arrived at-least-once from **SQS**. Naive consumers wrote duplicate rows and finance saw double invoices.

### Task

Make ingestion idempotent and operable.

### Action

- Idempotency keys on event IDs; upserts instead of blind inserts.
- Dead-letter queue and dashboards for poison messages.
- Batched PostgreSQL writes to avoid insert storms.

### Result

That class of finance tickets became uncommon. Strong “exactly once is a lie; idempotency is the design” story.

### Keywords

SQS, idempotency, billing, consumers, dead-letter, PostgreSQL.

---

## Story: Cost and cache (HarborCloud)

### Situation

Every API call hit PostgreSQL for plan entitlements. Month-end spikes broke customer SLOs. Non-prod ECS/RDS was oversized.

### Task

Protect the entitlement path and stop wasting AWS money.

### Action

- **Redis** cache in front of entitlement lookups with explicit TTL and invalidation on plan change.
- Rightsized RDS and idle non-prod ECS tasks with infra.

### Result

Entitlement **p99** stopped failing SLOs during spikes. Team reported **about 22% lower AWS cost** on that billing stack in 2024 H2. Use when asked about cost, caching, or partnership with infra.

### Keywords

Redis, cache, AWS cost, RDS, ECS, p99, SLO.

---

## Story: Golden path on EKS (Northwind Labs)

### Situation

Product squads copied brittle YAML and waited on a central person. New internal services took **about two weeks** to reach production.

### Task

Make the default path the safe path on **Kubernetes (EKS)**.

### Action

- Templates for FastAPI services: Deployment, Service, Ingress, HPA, probes.
- Scaffolding CLI: repo, GitHub Actions, baseline Terraform for IAM/S3/RDS hooks.
- Docs and office hours so adoption was a choice with support, not a mandate with no help.

### Result

**Time-to-first-deploy fell to about two days** for adopting teams. Most new Northwind backend services in 2026 started from the golden path. Primary **platform engineer** story.

### Keywords

platform, golden path, EKS, Kubernetes, Docker, Terraform, developer experience, CI/CD.

---

## Story: Observability paved road (Northwind Labs)

### Situation

Services shipped without traces. Incidents started with “ssh and guess.”

### Task

Make telemetry the default, not a ticket.

### Action

- OpenTelemetry in the FastAPI template.
- Prometheus scrape config and Grafana folder per team.
- Runbook skeletons for CrashLoop and RDS CPU.

### Result

Debug time dropped because dashboards existed on day one. Pair with the golden-path story; do not spend a whole loop on both unless asked.

### Keywords

OpenTelemetry, Prometheus, Grafana, observability, incident.

---

## Story: Internal docs RAG (Northwind Labs)

### Situation

Design docs lived in Markdown sprawl. Engineers asked in Slack. Leadership wanted “an internal ChatGPT.”

### Task

Ship something useful and honest, not a hallucinating demo.

### Action

- Ingested docs into **Chroma** with team and doc-type metadata.
- FastAPI query service; OpenAI-compatible embeddings.
- Small labeled question set to catch garbage retrieval.
- Stated limits: stale docs, chunk boundaries, not a source of legal truth.

### Result

Engineers could find auth and deploy designs without Slack archaeology. Prototype, **internal only**. Best **ML infra / LLM platform** story. Alex should say he did **not** train a foundation model.

### Keywords

RAG, Chroma, embeddings, LangChain, FastAPI, vector database, chunking, internal search.

---

## Story: GPU job queue (Northwind Labs)

### Situation

ML engineers shared SSH access to GPU boxes. Jobs collided. Artifacts lived on home directories.

### Task

A boring queue, not a new cluster product.

### Action

- Kubernetes Jobs on a GPU node pool.
- Python API to submit jobs; **PostgreSQL** for state; **S3** for artifacts.
- Naive FIFO with team quotas — Alex will name this as the next thing to improve.

### Result

Fewer collisions; no more “who is using GPU2.” Shows ML infra interest with production humility.

### Keywords

GPU, Kubernetes Jobs, ML infra, S3, job queue.

---

## Story: Cache stampede / Redis incident (HarborCloud, on-call)

### Situation

A TTL aligned across keys; cache expired together; PostgreSQL took the full entitlement load; p99 exploded.

### Task

Restore service and stop it recurring.

### Action

- Emergency: raised Redis memory and shed non-critical traffic using existing rate limits.
- Fix: jittered TTLs, slightly longer stale-while-revalidate, load test.
- Wrote a runbook.

### Result

No repeat of that failure mode in the following two quarters Alex was on the rotation. Classic incident story: blameless, specific, with a lasting fix.

### Keywords

incident, Redis, stampede, on-call, PostgreSQL load.

---

## Projects to mention (short list)

If an interviewer asks “what should I look at?” and there is no public GitHub of these fictional employers, speak to:

1. EKS golden path + scaffolding CLI (Northwind)
2. FastAPI metering API + SQS consumers (HarborCloud)
3. Order API latency + inventory reservations (LumenStack)
4. Chroma RAG docs assistant (Northwind)
5. GPU job queue (Northwind)

Do not claim open-source stars or real company names. All employers here are fictional demo data.

## What not to invent in interviews

- Live application status (“I have an onsite at X next Tuesday”) — that is not in this corpus.
- Foreign work authorization Alex does not have.
- Java/GCP/frontend depth he does not have.
- Research publications or a master’s degree.
