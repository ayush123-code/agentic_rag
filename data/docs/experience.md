---
doc_id: experience
title: Work experience — Alex Chen
uri: data/docs/experience.md
candidate_id: candidate-alex-chen
doc_type: experience
source_updated_at: 2026-11-01
---

# Experience

Role-by-role history for Alex Chen. Dates are employment dates, not application or interview dates. All employers and products below are fictional.

## Overview

About **five years** of full-time engineering, all based in Bengaluru:

1. LumenStack Technologies — Software Engineer (Jul 2021 – Aug 2023)
2. HarborCloud Systems — Backend Engineer (Sep 2023 – Mar 2025)
3. Northwind Labs — Platform Engineer (Apr 2025 – present as of 2026-11-01)

Stack through-line: **Python**, APIs, **PostgreSQL**, later **FastAPI**, **Redis**, **Docker**, **AWS**, then **Kubernetes** and light **RAG/LLM** tooling.

---

## LumenStack Technologies

### Role

**Software Engineer**  
Bengaluru, India · on-site / light hybrid  
July 2021 – August 2023

LumenStack was a B2B inventory and order-management product for mid-market retailers. Alex joined as a new graduate on the orders squad.

### Context

The product started as a Django monolith on PostgreSQL. Traffic grew through 2022, and p95 latency on the place-order path became a customer complaint. The team began extracting a few services rather than a full rewrite.

### Projects

#### Order API extraction

Alex owned the HTTP surface for creating and updating orders after it was split from the monolith.

- Implemented the order command API in Python (Django REST at first, later a FastAPI read path for high-QPS GETs).
- PostgreSQL tables for orders and line items; added covering indexes for merchant + created_at queries.
- Introduced Redis for idempotency keys so duplicate checkout retries did not double-charge inventory holds.

#### Inventory reservation service

- Built reservation and release flows so two concurrent checkouts could not oversell the same SKU.
- Used PostgreSQL row locks plus a short Redis TTL as a hint cache.
- Added structured logs and a Grafana dashboard for reservation failures.

#### Merchant reporting exports

- Nightly Celery jobs wrote CSV/Parquet-style exports to object storage.
- Reduced export timeout incidents by chunking queries instead of loading full merchant catalogs into memory.

### Impact

- Place-order **p95 latency dropped from about 800 ms to about 180 ms** after indexes, Redis idempotency, and the read-path split.
- Inventory oversell incidents on the reserved SKU path went from weekly pages to **rare** (none in the last two quarters Alex was on the squad).
- Merchant export jobs that previously timed out above ~2 million rows completed in a bounded window.

### Tech used

Python, Django, Django REST Framework, FastAPI (read APIs), PostgreSQL, Redis, Celery, Docker, AWS (RDS, S3), GitHub Actions (basic).

---

## HarborCloud Systems

### Role

**Backend Engineer**  
Bengaluru, India · hybrid  
September 2023 – March 2025

HarborCloud sold a multi-tenant usage-metering and billing backbone for SaaS companies. Alex joined to build customer-facing APIs and to harden the event pipeline.

### Context

Services were already containerized on **ECS**. The team needed a stable public API, cheaper data access, and fewer “bill is wrong” tickets.

### Projects

#### Public metering API (FastAPI)

- Designed versioned REST APIs with Pydantic models, API keys, and per-tenant rate limits in Redis.
- PostgreSQL as source of truth for meters, plans, and invoices; Redis for hot counters.
- OpenAPI as the contract used by customer integrations and an internal dashboard.

#### Event pipeline

- Ingested usage events from **AWS SQS**, with idempotent consumers and dead-letter handling.
- Batched writes to PostgreSQL to avoid one-row-per-event insert storms.

#### Cost and cache work

- Added a Redis cache in front of plan-entitlement lookups that ran on every API call.
- Partnered with infra to rightsize RDS and drop idle ECS tasks in non-prod.

#### Delivery

- Dockerized services with multi-stage builds.
- GitHub Actions: lint, pytest, image build, ECS deploy.

### Impact

- Entitlement lookup **p99** fell enough that customer SLOs on “can this tenant use this feature?” stopped failing during month-end traffic spikes.
- **About 22% lower AWS cost** on the billing stack’s RDS + ECS non-prod footprint after rightsizing and caching (team-reported, 2024 H2).
- Duplicate-event incidents that created double invoices were reduced by idempotency keys; finance tickets on that class of bug became uncommon.

### Tech used

Python, FastAPI, Pydantic, SQLAlchemy, PostgreSQL, Redis, Docker, AWS (ECS, SQS, RDS, ElastiCache, IAM, CloudWatch), GitHub Actions.

---

## Northwind Labs

### Role

**Platform Engineer**  
Bengaluru, India · hybrid  
April 2025 – present (snapshot date 2026-11-01)

Northwind Labs is a fictional applied-research and product studio. Alex works on the internal developer platform that product squads use to ship services.

### Context

Product teams were copying brittle deployment YAML and waiting on a central ops person. Northwind moved workloads toward **EKS** and wanted golden paths. Separately, research and product wanted a way to query internal design docs — which led to a small RAG prototype — and ML groups wanted a less manual GPU job queue.

### Projects

#### Internal developer platform on EKS

- Golden-path Helm/Kustomize-style templates for a Python/FastAPI service: Deployment, Service, Ingress, HPA, probes.
- Self-serve scaffolding CLI: new repo, CI workflow, baseline Terraform module for IAM + S3 + RDS hooks.
- **Reduced mean time to first production deploy for a new internal service from about two weeks to about two days** for teams that adopted the path.

#### Observability paved road

- Default OpenTelemetry instrumentation in the FastAPI template.
- Prometheus scrape configs and Grafana folders per team.
- Runbook skeleton for “pod crash looping” and “RDS CPU.”

#### Docs RAG assistant (ML-infra adjacent)

- Ingested internal Markdown/design docs into **Chroma**.
- Embeddings via an OpenAI-compatible API; query service in FastAPI.
- Metadata filters by team and doc type.
- Explicitly a **prototype used by internal engineers**, not a customer-facing agent product.

#### GPU job queue (ML infra interest)

- Kubernetes Jobs/CronJobs plus a small Python API to submit training or eval jobs onto a GPU node pool.
- S3 for artifacts; PostgreSQL for job state.
- Fair-share was naive (FIFO with team quotas), which Alex would improve in a dedicated ML infra role.

### Impact

- Majority of new Northwind backend services in 2026 started from the golden path rather than copied YAML.
- Incident debug time improved because traces, logs, and dashboards existed by default instead of as a follow-up ticket.
- Internal doc search answered “where is the auth design?” without Slack archaeology, with the usual RAG caveats (chunk quality, stale docs).
- ML engineers stopped SSHing into shared GPU boxes for every experiment.

### Tech used

Python, FastAPI, PostgreSQL, Redis, Docker, Kubernetes (EKS), Helm/Kustomize-style templates, AWS (EKS, IAM, S3, RDS, CloudWatch), Terraform (service modules), Prometheus, Grafana, OpenTelemetry, Chroma, OpenAI-compatible embeddings, GitHub Actions.

---

## Cross-role themes

### Reliability

Idempotency, timeouts, retries, and measuring latency. Incidents are treated as systems problems, not heroics.

### Data stores

PostgreSQL as source of truth; Redis as cache, lock, or hot counter — not as a second source of truth.

### Platform thinking

Templates and paved roads beat one-off hero deploys. Alex prefers making the next team faster to the same standard.

### What is not in this file

No recruiter conversations, no “applied to X on date Y,” no interview calendar, no live match scores.
