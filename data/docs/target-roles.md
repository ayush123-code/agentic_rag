---
doc_id: target-roles
title: Target roles and keywords — Alex Chen
uri: data/docs/target-roles.md
candidate_id: candidate-alex-chen
doc_type: target_roles
source_updated_at: 2026-11-01
---

# Target roles

Desired role families and must-have keywords for matching job descriptions to Alex Chen. This is a stable targeting document. It does not contain live match scores or a list of companies currently in process.

## Role families (priority order)

### 1. Backend Engineer

**Titles to match:** Backend Engineer, Senior Backend Engineer, Software Engineer (Backend), API Engineer, Python Engineer (backend).

**Shape:** own HTTP APIs and workers, PostgreSQL schema, caching, and production operations for a product surface.

**Why it fits:** five years of Python services at LumenStack and HarborCloud; FastAPI is the current default.

### 2. Platform Engineer

**Titles to match:** Platform Engineer, Infrastructure Engineer (application platform), Internal Developer Platform, Developer Experience / DevEx Engineer (platform, not only docs), Cloud Platform Engineer.

**Shape:** golden paths, Kubernetes, CI/CD, IAM, paved-road observability, self-serve scaffolding.

**Why it fits:** current role at Northwind Labs on EKS templates, CI, and time-to-first-deploy.

### 3. ML Infrastructure Engineer

**Titles to match:** ML Infrastructure Engineer, ML Platform Engineer, LLM Platform Engineer (infra, not research), Applied AI Platform (serving/RAG infra).

**Shape:** training/eval job queues, GPU node pools, artifact stores, and **serving** retrieval or model APIs. Not “hire a scientist to invent a model.”

**Why it fits:** GPU job queue + internal RAG (Chroma, FastAPI) at Northwind. Stretch family — Alex is explicit that this is interest plus some production, not a research pedigree.

### 4. Secondary: backend-leaning SRE

**Titles to match:** Site Reliability Engineer, Production Engineer — only if the team writes service code and Python is welcome.

**Skip if:** the role is pager-only for systems Alex would not build, or is Java/Go-only with no Python path.

## Must-have keywords

A posting is a strong retrieval candidate when several of these appear **and** the work is real (not a keyword stuffing list):

### Core (expect most of these)

- Python
- FastAPI (or “Python web APIs” / Starlette / similar)
- PostgreSQL (or “relational databases” with Postgres implied)
- Redis
- Docker
- AWS
- Kubernetes (especially for platform roles; still valuable for backend)

### Strong positive

- Internal developer platform, golden paths, paved road, DevEx platform
- Terraform or Infrastructure as Code
- CI/CD, GitHub Actions
- Observability, OpenTelemetry, Prometheus, Grafana
- SQS or other queues, event-driven, idempotency
- RAG, embeddings, vector database, Chroma, LangChain (for ML infra / LLM platform postings)
- EKS, ECS, RDS, IAM, S3

### Leveling keywords that fit ~5 years

- Senior (yes, if the bar is “owns a service,” not “staff+ org-wide architecture only”)
- Mid-level / L4-ish
- Individual contributor

Staff/Principal-only postings that require 10+ years or managing managers are a poor fit unless the team is flexible.

## Keywords that should not force a match

These may appear in otherwise good postings; they are not must-haves for Alex:

- Go, Java, Scala, Kafka (nice if Python remains primary)
- GCP, Azure
- React, TypeScript frontend
- PyTorch research, CUDA, papers

If the posting is **primarily** those, deprioritize.

## Negative keywords (hard or soft)

### Hard no (industry)

- Gambling, casino, sportsbook, real-money gaming, betting
- Crypto exchange, crypto trading, market making (crypto), token trading desk

### Soft no (role)

- “Frontend engineer”
- “Mobile engineer”
- “Research scientist,” “Staff ML Researcher”
- “Engineering manager,” “people manager”
- Unpaid multi-day take-home as the only onsite filter (process preference)

## How a good JD reads

**Good backend JD:** Python, APIs, PostgreSQL, Redis, AWS, Docker; Kubernetes a plus; product ownership; hybrid Bengaluru or remote India.

**Good platform JD:** Kubernetes, AWS, CI/CD, developer self-serve, Terraform; Python for platform APIs/tooling; EKS.

**Good ML infra JD:** Kubernetes Jobs or similar, GPU capacity, pipelines, model/RAG serving; Python; not “must have a PhD and first-author NeurIPS.”

## Compensation and location reminders for matching

When ranking roles, still apply `preferences.md`:

- India: floor **₹35,00,000 INR CTC**
- Hybrid Bengaluru or remote India preferred
- Foreign roles need **sponsorship** — do not treat “must already have US work auth” as a match unless Alex’s profile changes (it has not)

## Out of scope for this file

Do not append live scores, “currently interviewing at…,” or email threads. Those are not stable corpus facts.
