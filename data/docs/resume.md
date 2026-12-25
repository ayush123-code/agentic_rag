---
doc_id: resume
title: Canonical resume — Alex Chen
uri: data/docs/resume.md
candidate_id: candidate-alex-chen
doc_type: resume
source_updated_at: 2026-11-15
---

# Alex Chen

**Backend / Platform Engineer**  
Bengaluru, India · Indian citizen · Open to hybrid Bengaluru, remote India, or relocation with visa sponsorship  
alex.chen.demo@example.com · candidate-alex-chen

Canonical resume text. Facts match `profile.md`, `experience.md`, `education.md`, `skills.md`, and `preferences.md`. Snapshot date for employment: **1 November 2026**. This file was last copy-edited **15 November 2026**. It is not a live job tracker.

## Summary

Backend and platform engineer with **about five years** of experience shipping Python services, PostgreSQL/Redis data paths, and AWS/Kubernetes production systems. Recently focused on an internal developer platform (EKS golden paths) and a modest RAG prototype over internal docs. Seeking **Backend Engineer**, **Platform Engineer**, or **ML Infrastructure** roles. Hybrid or remote. India compensation discussions start at **₹35,00,000 INR CTC**. Not interested in gambling or crypto trading firms.

## Skills

**Languages:** Python, SQL, Bash; familiar with Go (not primary)

**Frameworks:** FastAPI, Pydantic, SQLAlchemy, pytest; Django (earlier)

**Data:** PostgreSQL, Redis

**Infra:** Docker, Kubernetes (EKS), AWS (IAM, S3, RDS, ECS, EKS, SQS, ElastiCache, CloudWatch), Terraform (service modules), GitHub Actions

**Observability:** Prometheus, Grafana, OpenTelemetry

**Applied ML infra / RAG:** Chroma, OpenAI-compatible embeddings, FastAPI retrieval services, Kubernetes Jobs for GPU training queues

## Experience

### Platform Engineer — Northwind Labs

Bengaluru, India · Hybrid · April 2025 – present

Internal developer platform for a fictional product studio.

- Built EKS golden-path templates for Python/FastAPI services (Deployment, probes, HPA, CI, baseline IAM/S3/RDS Terraform).
- Cut **time-to-first-production-deploy for new internal services from ~2 weeks to ~2 days** for adopting teams.
- Added a paved road for OpenTelemetry, Prometheus, and Grafana so new services shipped with dashboards instead of a follow-up ticket.
- Prototyped an internal **docs RAG assistant** (Chroma + FastAPI + embeddings) with team/doc-type metadata filters.
- Shipped a simple **GPU job queue** (Kubernetes Jobs, PostgreSQL job state, S3 artifacts) so ML engineers stopped sharing SSH boxes.

### Backend Engineer — HarborCloud Systems

Bengaluru, India · Hybrid · September 2023 – March 2025

Usage metering and billing APIs for SaaS customers (fictional product).

- Designed FastAPI metering APIs with Pydantic contracts, API keys, and Redis rate limits; PostgreSQL as source of truth.
- Implemented idempotent **SQS** consumers and dead-letter handling to stop duplicate-event double invoices.
- Cached entitlement lookups in Redis; partnered on RDS/ECS rightsizing for **~22% lower AWS cost** on that stack in 2024 H2.
- Owned Docker multi-stage builds and GitHub Actions deploy to ECS.

### Software Engineer — LumenStack Technologies

Bengaluru, India · July 2021 – August 2023

B2B order and inventory product (fictional).

- Extracted the order command/read APIs from a Django monolith toward service boundaries; FastAPI for high-QPS reads.
- Dropped place-order **p95 latency from ~800 ms to ~180 ms** via indexes, Redis idempotency keys, and read-path split.
- Built inventory reservation to prevent oversell under concurrent checkouts (PostgreSQL locks + Redis hint cache).
- Reworked Celery export jobs so large merchant catalogs finished without timeouts.

## Education

**B.Tech, Computer Science and Engineering** — PES University, Bengaluru · 2017 – 2021

## Certifications

- AWS Certified Solutions Architect – Associate (March 2024)
- Certified Kubernetes Administrator (CKA) (September 2025)

## Preferences (short)

- **Work mode:** hybrid Bengaluru or remote India; relocation only with employer visa sponsorship (no existing US/EU/Singapore work auth).
- **Floor:** ₹35,00,000 INR CTC for India-based roles.
- **No-go:** gambling, real-money gaming, crypto trading firms / centralized exchanges.

## Notes for ingest

This resume is the canonical prose snapshot. If another document disagrees, prefer the combination of dated experience bullets here plus `experience.md` for project detail. Never encode live application status, recruiter emails, interview calendars, or match scores in this resume.
