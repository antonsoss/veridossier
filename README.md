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

The project uses pinned stable releases. The Day 3 retrieval dependencies were checked against PyPI on August 13, 2026, and exact direct versions are kept in the repository.

| Technology | Version | What it does |
| --- | --- | --- |
| Python | 3.14.6 | Runs the API and, later, the document and AI pipeline. |
| FastAPI | 0.141.1 | Exposes typed HTTP endpoints to the Angular application. |
| Pydantic | 2.13.4 | Validates API responses and configuration values. |
| pypdf | 6.14.2 | Extracts title metadata and page text from uploaded PDFs. |
| PyMongo | 4.17.0 | Connects the Python application to local MongoDB. |
| MongoDB | 8.2.12 | Stores document metadata and, later, extracted evidence. |
| Sentence Transformers | 5.7.0 | Loads the local Multilingual-E5-small embedding model. |
| Multilingual-E5-small | local model cache | Converts questions and page-aware passages into comparable vectors without sending text to an API. |
| FAISS CPU | 1.15.0 | Stores a rebuildable local vector index that maps nearest vectors back to MongoDB chunk identifiers. |
| NumPy | 2.5.2 | Holds embedding matrices in the format FAISS expects. |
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

## Day 3 hybrid retrieval

Day 3 retrieves evidence only. It does not invoke Qwen or generate a final answer yet.

The retrieval flow is:

```text
Question
├── Semantic search: Multilingual-E5-small → FAISS → MongoDB chunk IDs
└── Keyword search: MongoDB text index over passage text, document title, agency, and regulatory references
    ↓
Reciprocal-rank fusion
    ↓
Ranked page-aware evidence passages
```

MongoDB remains the authoritative source for passage text and metadata. FAISS stores only vectors plus the chunk identifier mapping needed to fetch the authoritative passage from MongoDB. The FAISS files are written under `runtime_data/vector_indexes/` and can be rebuilt from MongoDB at any time.

The E5 model is configured with `local_files_only=true` by default. For a zero-egress demo, preload `intfloat/multilingual-e5-small` onto the machine before the demo, then run the app normally with outbound network access blocked.

Model inference still happens locally after the model is cached. The only egress risk is the one-time model download itself: it does not send PDFs or questions, but it does create an outbound request to fetch model files. Treat that as a setup step, not normal runtime behavior.

The safest one-time preparation command is:

```bash
.venv/bin/python tools/prepare_embedding_model.py
```

For local development convenience, you can also let FastAPI download the model at startup if it is missing:

```bash
VERIDOSSIER_EMBEDDING_MODEL_AUTO_DOWNLOAD=true .venv/bin/uvicorn veridossier.api.main:app --reload
```

Keep `VERIDOSSIER_EMBEDDING_MODEL_AUTO_DOWNLOAD=false` before presenting the zero-egress runtime. The auto-download flag is only for preparing a development machine while online.

The Day 3 API endpoint is:

```http
POST /api/search
```

Example request:

```json
{
  "workspace_id": "demo",
  "query": "What evidence supports the proposed shelf life?",
  "agency_filters": ["Health Canada", "FDA", "EMA"],
  "document_ids": [],
  "limit": 6
}
```

The `/ask` page shows a temporary retrieval-debug view with passage text, document title, agency, page, semantic rank, keyword rank, and final hybrid rank.

## Status

Day 1 full-stack foundation: Angular, FastAPI, and MongoDB with live system status.
Day 2 document ingestion: local PDF upload, page-aware passages, MongoDB document storage, and Library management.
Day 3 hybrid retrieval: local E5 embeddings, FAISS vector indexing, MongoDB keyword search, reciprocal-rank fusion, and retrieval-debug UI.
