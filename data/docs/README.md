---
doc_id: docs-readme
title: Demo corpus README
uri: data/docs/README.md
candidate_id: candidate-alex-chen
doc_type: readme
source_updated_at: 2026-11-01
---

# Job-hunt RAG corpus (fictional demo)

This directory is a **fictional** candidate corpus for an agentic RAG job-hunt assistant. Chroma (or another vector store) should ingest these Markdown files as **stable profile documents**.

**This is not real personal data.** The candidate Alex Chen, employers, metrics, emails, and credential dates are invented for local demos.

## What belongs here

Stable facts that change slowly:

- Identity, target titles, skills, preferences
- Work history, education, canonical resume
- Role-family keywords and reusable STAR stories

## What must not belong here

Live operational data — keep it out of these files and out of this ingest path:

- Recruiter emails and outreach threads
- Application status, ATS stages, offers
- Interview calendars and scheduled loops
- Changing match scores against job descriptions

## Files

| File | `doc_id` | `doc_type` | Purpose |
| --- | --- | --- | --- |
| `profile.md` | `profile` | `profile` | Name, targets, years of experience, location, work authorization, summary |
| `skills.md` | `skills` | `skills` | Languages, frameworks, tools, strengths, gaps |
| `preferences.md` | `preferences` | `preferences` | Hybrid/remote, INR salary floor, company size, visa, no-go industries, location |
| `experience.md` | `experience` | `experience` | Roles and projects with impact, split by job/project headings |
| `education.md` | `education` | `education` | Degrees, certifications, courses |
| `resume.md` | `resume` | `resume` | Canonical resume text aligned with the other docs |
| `target-roles.md` | `target-roles` | `target_roles` | Role families and must-have keywords |
| `interview-stories.md` | `interview-stories` | `interview_stories` | STAR stories and projects to mention |
| `README.md` | `docs-readme` | `readme` | This file — schema and ingest notes |

`uri` for each file is `data/docs/<filename>` (for example `data/docs/profile.md`).

`candidate_id` for every file is **`candidate-alex-chen`**.

## YAML front matter schema

Every Markdown file in this folder starts with YAML front matter:

```yaml
---
doc_id: string          # stable id, unique within this corpus
title: string           # human title
uri: data/docs/<file>   # ingest URI
candidate_id: candidate-alex-chen
doc_type: string        # profile | skills | preferences | experience | education | resume | target_roles | interview_stories | readme
source_updated_at: YYYY-MM-DD   # ISO date; corpus is mostly 2026-11-01
---
```

`source_updated_at` is a **document snapshot date**, not an application event time. Most files use `2026-11-01`. `resume.md` uses `2026-11-15` (copy-edit only; employment facts still freeze at 1 November 2026).

## Chunking

Body copy uses Markdown headings (`#`, `##`, `###`) so recursive / header-aware splitters can cut on sections (role, project, skill group, STAR story).

## Consistency snapshot (Alex Chen)

- Bengaluru, India; ~5 years; Indian citizen
- Backend / platform engineer; ML infra interest
- Python, FastAPI, PostgreSQL, Redis, Docker, Kubernetes, AWS, some RAG/LLM (Chroma)
- Hybrid or remote; salary floor ₹35,00,000 INR CTC
- No gambling or crypto trading firms
- Relocation only with explicit visa sponsorship (no existing US/EU/Singapore work auth)

If two files appear to disagree, treat `experience.md` + `resume.md` as canonical for history, `preferences.md` for constraints, and `profile.md` for identity.
