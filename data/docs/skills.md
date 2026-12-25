---
doc_id: skills
title: Skills inventory — Alex Chen
uri: data/docs/skills.md
candidate_id: candidate-alex-chen
doc_type: skills
source_updated_at: 2026-11-01
---

# Skills

Skill inventory for Alex Chen (`candidate-alex-chen`). Levels are self-assessed for a ~5-year backend / platform engineer. This is not a live skills graph and does not include recruiter scorecards.

## Languages

### Python

Primary language since 2021. Used daily for FastAPI services, workers, CLI tooling, and infrastructure glue. Comfortable with typing, asyncio for I/O-bound APIs, pytest, packaging, and production debugging. This is the language Alex wants to keep as the core of the next role.

### SQL

Strong working SQL against PostgreSQL: schema design, indexes, EXPLAIN, migrations, and query tuning. Not a dedicated DBA.

### Go

Read-level and small services. Has contributed bugfixes to an internal Go sidecar at Northwind Labs but would not claim production Go ownership as a strength. Willing to grow if the team is Python-primary or mixed.

### Other

Bash and a little PowerShell for automation. YAML for Kubernetes and CI. JavaScript only for light internal dashboards; not a frontend candidate. No production Java, C++, or Rust.

## Frameworks and libraries

### FastAPI and Pydantic

Default HTTP stack since HarborCloud (2023). Uses dependency injection, pydantic-settings, OpenAPI generation, and structured error models. Prefers FastAPI over Django for new services; Django experience is from LumenStack (2021–2023) and is maintenance-level, not a target.

### SQLAlchemy and Alembic

ORM plus migrations on PostgreSQL. Can work in Core SQL when the ORM gets in the way.

### Async workers and messaging

Celery at LumenStack; Redis Streams and AWS SQS at HarborCloud and Northwind. Familiar with idempotent consumers and retry/backoff.

### RAG / LLM tooling (applied, not research)

Hands-on with a small internal docs assistant at Northwind Labs: embeddings via an OpenAI-compatible API, **Chroma** as the vector store, LangChain-style retrieval chains, and a FastAPI query service. Has skimmed LangGraph for agent-style flows but has not shipped a multi-agent production system. Comfortable discussing chunking, metadata filters, and evaluation at a practitioner level. Not an ML researcher and does not claim training foundation models.

## Tools and infrastructure

### Data stores

- **PostgreSQL:** primary system of record across all three roles.
- **Redis:** caching, rate limits, locks, and short-lived streams. Operated Redis as a cache tier, not as a cluster SRE specialist.

### Containers and orchestration

- **Docker:** multi-stage builds, local compose, image hygiene.
- **Kubernetes:** EKS at Northwind Labs — Deployments, Services, Ingress, ConfigMaps/Secrets, HPA, basic NetworkPolicy. Holds CKA (2025). Not a full-time cluster operator for multi-tenant public cloud Kubernetes products.

### AWS

Practical services: IAM (roles, least privilege), S3, RDS (PostgreSQL), ElastiCache (Redis), SQS, ECS (HarborCloud), EKS (Northwind), CloudWatch, ALB. Some Terraform for service modules; not a dedicated cloud architect. Limited GCP/Azure — would need ramp-up.

### Observability and delivery

Prometheus, Grafana, OpenTelemetry traces (Northwind). GitHub Actions for CI/CD. Structured logging. Incident runbooks. Terraform (modules, not org-wide landing zones).

## Strengths

1. **API design and production Python.** Clear contracts, pagination, authn/authz hooks, and boring reliability.
2. **Data path performance.** Indexes, caching, and measuring p95/p99 instead of guessing.
3. **Developer platforms.** Golden-path templates, paved-road CI, and reducing time-to-first-deploy.
4. **Debugging across layers.** App, Postgres, Redis, and Kubernetes logs/metrics in one incident.
5. **Pragmatic RAG.** Can stand up retrieval over internal docs without turning the team into a research lab.
6. **Communication.** Writes design docs and incident notes that other engineers can follow.

These strengths should be the default retrieval hits for “what is Alex good at.”

## Gaps and non-goals

Honest gaps, so the assistant does not oversell:

- **ML research / model training.** Can run training jobs on a queue; cannot lead a research org or invent new architectures.
- **Frontend and mobile.** Not targeting React/iOS/Android ownership.
- **Java / Spring, .NET, PHP.** No production depth.
- **GCP and Azure.** AWS-shaped experience only.
- **Deep networking / eBPF / kernel.** Kubernetes user, not CNI author.
- **Go as primary language.** Fine as a secondary; not a Go platform expert.
- **People management.** Individual contributor. Open to informal mentoring, not an EM search.

## Skill map by target role

### Backend engineer

Must-use: Python, FastAPI, PostgreSQL, Redis, Docker, pytest, AWS basics.

Nice-to-have already present: SQS, observability, Kubernetes literacy.

### Platform engineer

Must-use: Kubernetes, Docker, AWS (EKS/IAM), CI/CD, Terraform-enough, golden paths.

Nice-to-have: developer portals, paved-road templates, cost awareness.

### ML infrastructure

Present: job queues, GPU node pools at a basic level, RAG serving (FastAPI + Chroma), experiment-adjacent storage on S3.

Missing: Spark/Ray expertise, feature-store products at scale, CUDA kernel work.

## Recency

Skills with daily or weekly use as of 2026-11-01: Python, FastAPI, PostgreSQL, Redis, Docker, Kubernetes, AWS, GitHub Actions, Prometheus/Grafana.

Skills used in the last 18 months but not daily: Django, Celery, ECS, LangChain/Chroma RAG prototype.

Skills not claimed: live application tracking tools, recruiter CRMs, or interview score dashboards.
