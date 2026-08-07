# VeriDossier

**Regulatory intelligence that never leaves your environment.**

VeriDossier is a zero-egress regulatory evidence assistant for life-sciences teams. The MVP will ingest local PDFs, retrieve relevant passages, generate grounded answers with a local language model, and link every claim to page-level evidence.

## MVP boundary

- Local, self-managed MongoDB for document metadata and passages
- Local PDF ingestion and page-aware chunking
- Hybrid lexical and semantic retrieval
- Local language-model inference
- Citation validation and evidence-based abstention
- Runtime operation with outbound network access blocked

The first milestone is deliberately small: one PDF, one question, one supported answer, and one correct page citation.

## Repository map

```text
frontend/                 Angular web application
src/veridossier/
├── api/          FastAPI endpoints and response contracts
├── settings.py   Validated local environment configuration
├── database.py   MongoDB connection and health reporting
├── domain/       Shared document, passage, citation, and answer models
├── ingestion/    PDF extraction, cleaning, chunking, and manifests
├── storage/      MongoDB persistence and indexes
├── retrieval/    Lexical, semantic, and hybrid search
├── generation/   Local-model prompting and answer generation
├── evidence/     Citation validation and abstention
├── security/     Offline guards, integrity checks, and audit events
└── evaluation/   Retrieval and grounding evaluation
```

Sensitive documents, extracted text, embeddings, model files, and audit logs are excluded from Git.

## Brand system

The Angular frontend applies the Antonio Sosa Brand System from `antonsoss-brand-system` commit `a51e282dbf2f3cc32b6a506074ca84c350a74863`. It uses the canonical semantic colour tokens, self-hosted Inter and JetBrains Mono fonts, responsive light/dark AS Shell logo assets, and the adaptive AS Shell favicon. All assets are served locally so branding adds no runtime network dependency.

## Day 1 technology decisions

The project uses the latest stable releases available on August 2, 2026. Exact direct versions and dependency lockfiles are kept in the repository.

| Technology | Version | What it does |
| --- | --- | --- |
| Python | 3.14.6 | Runs the API and, later, the document and AI pipeline. |
| FastAPI | 0.141.1 | Exposes typed HTTP endpoints to the Angular application. |
| Pydantic | 2.13.4 | Validates API responses and configuration values. |
| pypdf | 6.14.2 | Extracts title metadata and page text from uploaded PDFs. |
| PyMongo | 4.17.0 | Connects the Python application to local MongoDB. |
| MongoDB | 8.2.12 | Stores document metadata and, later, extracted evidence. |
| Angular | 22.1 | Provides the local Library and Ask web interface. |
| Angular Material | 22.1 | Supplies accessible UI building blocks without a cloud dependency. |
| ReportLab | 5.0.0 | Generates synthetic local-only PDFs for MVP testing. |

## Run the Day 1 foundation

Create local configuration once:

```bash
cp .env.example .env
```

Start the local container runtime and MongoDB:

```bash
colima start
docker-compose up -d mongodb
```

Start FastAPI:

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install --no-deps -e .
.venv/bin/uvicorn veridossier.api.main:app --reload
```

Start Angular in a second terminal:

```bash
cd frontend
npm ci
npm start
```

Open `http://localhost:4200`. The application header should show `MongoDB connected`.

Run the tests:

```bash
.venv/bin/pytest
cd frontend && npm test
```

## Passage length

During PDF ingestion, VeriDossier splits extracted page text into page-aware passages. A passage is currently capped at about 900 characters. The chunker keeps adding paragraphs until the next paragraph would exceed that limit, then starts a new passage. If one paragraph is too long, it splits by sentence and only hard-splits as a fallback.

Passages never cross page boundaries. That keeps retrieval precise and lets future answers cite the original PDF page.

## Status

Day 1 full-stack foundation: Angular, FastAPI, and MongoDB with live system status.
Day 2 document ingestion: local PDF upload, page-aware passages, MongoDB document storage, and Library management.
