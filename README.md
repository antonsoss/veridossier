# VeriDossier

**Regulatory intelligence that never leaves your environment.**

A zero-egress AI portfolio project for ingesting regulatory PDFs, retrieving page-level evidence, generating local grounded answers, and validating citations before an answer reaches the user.

## Overview

VeriDossier is a local-first regulatory evidence assistant for life-sciences teams. It stores uploaded PDFs locally, extracts page-aware passages into MongoDB, retrieves evidence with hybrid search, runs a local Qwen model through llama.cpp, and validates every citation against the original source passage.

> [!IMPORTANT]
> After setup downloads are complete, the intended runtime makes no external AI requests and should run with outbound network access blocked.

### Portfolio alignment

| Component | Capabilities demonstrated |
| --- | --- |
| FastAPI service | Typed APIs, configuration, health checks, local AI orchestration |
| Angular app | Library, Ask, Compare, About views with typed API services and branded UI |
| PDF ingestion | Validation, SHA-256 hashing, local PaddleOCR, page-aware passages |
| Hybrid retrieval | MongoDB keyword search, E5 embeddings, FAISS, reciprocal-rank fusion |
| Local generation | Qwen3-1.7B Q4_K_M GGUF through llama.cpp with structured claims |
| Citation validation | Workspace, chunk, page, and exact-quote checks before display |

## Current results

| Capability | Status |
| --- | --- |
| Local PDF upload and Library | Working |
| MongoDB document and passage storage | Working |
| Hybrid retrieval endpoint | Working |
| Ask page with local answer workflow | Working |
| Cross-agency comparison view | Working |
| Citation validation and safe fallback | Working |
| Qwen3-1.7B generation feasibility pilot | Passed and frozen |
| Sanitized evaluation suite | Working |
| Zero-egress status verification | Working |
| External AI calls during intended runtime | 0 |

The key result is evidence discipline: VeriDossier does not treat generated text as evidence unless it can link the answer back to validated local source text.

### Experiment generation baseline

The proposal baseline is the repository default for experiments:

| Setting | Default |
| --- | --- |
| Generation model | `ggml-org/Qwen3-1.7B-GGUF:Q4_K_M` |
| Context size | `4,096` tokens |
| Maximum output | `512` tokens |

For these experiments, keep `VERIDOSSIER_GENERATION_MODEL_REF` pointed at this Qwen3-1.7B artifact; the repository must not silently switch to a larger generation model.

### Generation feasibility pilot

The local Qwen3-1.7B generation path has been piloted and frozen with `tools/run_generation_pilot.py`. The fixture contains 16 bilingual cases: eight answerable and eight deliberately unsupported questions, using real English/French Health Canada monograph excerpts. The pilot exercises the production question-answering path, grammar-constrained JSON, citation validation, abstention, latency, peak RSS, and zero-egress checks.

The frozen run uses the GGUF at `models/qwen3-1.7b-q4_k_m.gguf` with SHA-256 `d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5`. The complete configuration is recorded in `config/generation-pilot.freeze.json`; the local model and report artifacts remain ignored.

| Pilot measure | Result |
| --- | --- |
| JSON validity | 100% (16/16) |
| Citation selection success | 100% (8/8 answerable) |
| Raw quote copying | 87.5% (7/8); the service maps quote IDs to authoritative exact text |
| Final validated citation success | 100% (8/8) |
| Final served-language compliance | 100% (8/8 answerable) |
| Raw model-language compliance | 50% (4/8); Qwen sometimes prefixes French answers with `Yes,` |
| Supported-answer rate | 100% (8/8) |
| Useful abstention rate | 100% (8/8 unsupported) |
| Median / maximum latency | 3,236.5 ms / 7,145 ms |
| Peak child RSS | 1,845.36 MB |
| Zero-egress | Python external probe blocked; no non-loopback connections observed; `--offline` and local model path used |

The service removes a leading yes/no confirmation when a grounded claim is available, and abstains when claims are absent or fail the local lexical grounding guard. This keeps the final response in the question language and prevents an exact but semantically unsupported quote from becoming an answer. The raw model metrics remain in `evals/results/generation-pilot-report.json` for the final report.

To repeat the frozen pilot after preparing the local model:

```bash
./.venv/bin/python tools/run_generation_pilot.py \
  --seed 42 \
  --freeze-config config/generation-pilot.freeze.json
```

### Proposal-aligned retrieval protocol

The retrieval experiment uses one fixed protocol so results are reproducible:

| Setting | Default |
| --- | --- |
| Passage tokenizer | Fast tokenizer for `intfloat/multilingual-e5-small` |
| Passage size | `300` tokenizer tokens |
| Passage overlap | `60` tokenizer tokens within the same page |
| Page boundaries | Never crossed; overlap never carries to another page |
| Evidence returned | Top `5` hybrid-search passages |
| Generation input | Retrieved passages are not truncated by character count |

The FAISS index signature includes the embedding model and chunking settings. After documents are re-ingested, the next retrieval automatically rebuilds an index whose protocol metadata no longer matches the previous one.

## Retrieval protocol implementation record

This section records the implementation decisions that will form the technical basis of the final report.

### Problem addressed

The submitted proposal defined a retrieval experiment using top-five evidence, 300-token passages, and 60-token overlap. The repository had drifted from that protocol: retrieval defaults allowed six results, passages were created with a character limit, and there was no overlap. The implementation now treats the proposal as the experiment contract rather than as an informal target.

### Design decisions

| Decision | Rationale |
| --- | --- |
| Token-based chunking | A tokenizer-based limit is reproducible across English and French and matches the proposal more directly than a character count. |
| E5 tokenizer | Passage boundaries use the fast tokenizer for the same `intfloat/multilingual-e5-small` model used for embeddings. |
| Page-bounded windows | A passage never crosses a PDF page, preserving page-level citation validity. |
| 60-token overlap | Adjacent windows retain boundary context without mixing evidence from separate pages. |
| Top-five evidence | Retrieval, generation, comparison, UI, and evaluation inputs use the same maximum evidence count. |
| No character truncation | The complete stored passage is supplied to generation so the 300-token protocol is not silently changed later. |

### Implementation map

The protocol is implemented in the following layers:

1. `Settings` defines the 300/60 chunking defaults and rejects invalid overlap values.
2. PDF ingestion loads the local fast E5 tokenizer, creates offset-preserving windows, and resets passage numbering for each page.
3. `DocumentStore` passes the configured tokenizer and chunk sizes into MongoDB ingestion.
4. Search and generation request models cap evidence at five passages; the Angular Ask and Compare pages use five as well.
5. Evaluation datasets and runners use the same limit, keeping experiment inputs aligned with the application.
6. FAISS metadata and signatures include the embedding model and chunking settings, so a changed protocol cannot silently reuse an old vector index.

### Reproducibility and migration notes

The embedding model and tokenizer must be prepared before ingestion. New uploads use the protocol above. Existing MongoDB documents retain their previously stored passages; they must be removed and uploaded again through Library after a chunking-protocol change. The next retrieval rebuilds the workspace FAISS cache from the new MongoDB passages. No PDFs, MongoDB data, embeddings, FAISS indexes, or model files are committed to the repository.

This change establishes the experimental protocol but does not yet claim an improvement in retrieval or answer quality. Those claims require running the evaluation suite on the re-ingested corpus and recording retrieval, citation, generation, latency, and memory results.

### Implementation status for the report

| Item | Status |
| --- | --- |
| Proposal-aligned chunking and top-five evidence | Implemented |
| English/French page-preserving passage creation | Implemented in the ingestion path |
| FAISS protocol invalidation | Implemented; rebuild occurs on next retrieval |
| Regression tests for overlap, defaults, validation, and full passage preservation | Added |
| Full pytest run in this checkout | 55 passed, 2 skipped because PaddleOCR models are not prepared |
| Runtime corpus re-ingestion and end-to-end evaluation | Pending local model, MongoDB, and corpus setup |

## Workflow

| Component | Main output |
| --- | --- |
| PDF ingestion | Stored PDF, metadata, page-aware PaddleOCR passages |
| MongoDB | Authoritative document and passage store |
| E5 + FAISS | Semantic matches mapped to MongoDB chunks |
| MongoDB text index | Exact keyword and regulatory-reference matches |
| Hybrid ranking | Ranked local evidence packet |
| Qwen + llama.cpp | Local structured answer attempt |
| Citation validator | Supported claims or abstention |
| Angular UI | Library, Ask, Compare, About presentation |

## Repository structure

```text
├── config/              # Example local configuration
├── evals/               # Sanitized evaluation datasets, runner, and ignored reports
├── frontend/            # Angular application and local brand assets
├── models/              # Ignored local model artifacts placeholder
├── runtime_data/        # Ignored local PDFs and FAISS indexes
├── src/veridossier/     # FastAPI service and Python package
│   ├── api/             # HTTP endpoints
│   ├── domain/          # Shared request/response models
│   ├── evidence/        # Citation validation
│   ├── generation/      # Qwen and llama.cpp integration
│   ├── ingestion/       # PDF extraction and chunking
│   ├── retrieval/       # Semantic, keyword, and hybrid search
│   └── storage/         # MongoDB access
├── tests/               # Backend tests
├── tools/               # Demo and model-preparation scripts
├── compose.yaml         # Local MongoDB service
└── pyproject.toml       # Python project metadata
```

## Data architecture

```mermaid
flowchart LR
    subgraph Setup["Connected setup"]
        M1["E5 model cache"]
        M2["Qwen GGUF cache"]
        M3["llama.cpp"]
        M4["PaddleOCR model files"]
    end

    subgraph Runtime["Zero-egress runtime"]
        A["Local PDFs"]
        B["PDF ingestion<br/>validate, hash, run PaddleOCR, chunk"]
        C["MongoDB<br/>documents, chunks, audit_events"]
        D["E5 embeddings"]
        E["FAISS index"]
        F["MongoDB keyword search"]
        G["Hybrid retrieval"]
        H["Qwen via llama.cpp"]
        I["Citation validator"]
        J["Angular UI"]
    end

    M1 -. prepared before demo .-> D
    M2 -. prepared before demo .-> H
    M3 -. installed before demo .-> H
    M4 -. prepared before demo .-> B
    A --> B --> C
    C --> D --> E --> G
    C --> F --> G
    G --> H --> I --> J
    C --> I
```

| Layer | Location | Git policy |
| --- | --- | --- |
| PDFs | `runtime_data/documents/` | Ignored |
| Passages and metadata | Local MongoDB | Runtime state |
| Vectors | `runtime_data/vector_indexes/` | Ignored and rebuildable |
| Evaluation reports | `evals/results/`, MongoDB `evaluation_runs` | Ignored local results |
| UI and API | `frontend/`, `src/veridossier/` | Committed |

## Data

No PDFs, extracted text, embeddings, model files, audit logs, or FAISS indexes are committed. Demo data should be public regulatory documents or fictional PDFs generated locally.

### Preparing local model artifacts

```bash
.venv/bin/python tools/prepare_embedding_model.py
brew install llama.cpp
.venv/bin/python tools/prepare_generation_stack.py
```

Prepare PaddleOCR's models once while online. The API and the OCR worker use the same Python 3.13 environment. The API starts OCR in a separate process for each upload.

```bash
.venv/bin/python src/veridossier/ingestion/paddleocr_worker.py --prepare
```

The preparation command saves the pinned OCR models under `models/paddleocr`. The recognition model handles English and French text. At runtime the worker uses these local files and blocks Python network access. Set `VERIDOSSIER_OCR_MODEL_DIR` in `.env` if you use a different path. CPU OCR can take several minutes for a dense monograph. For long documents, you can adjust `VERIDOSSIER_OCR_TIMEOUT_SECONDS` (default 600).

Keep model auto-download flags disabled before a zero-egress demo.
If you want the status panel to show approved model checksums, record local model files into the ignored runtime manifest:

```bash
.venv/bin/python tools/record_model_checksums.py --model ggml-org/Qwen3-1.7B-GGUF:Q4_K_M /path/to/qwen.gguf
```

### Building the local evidence base

Start MongoDB, run the app, and upload PDFs from Library. PaddleOCR reads every page, including scans, and keeps the original page numbers. Ingestion detects English or French from the recognized text, stores the detection method and confidence, and saves 300-token E5-tokenizer passage windows in MongoDB with 60-token overlap. Windows never cross page boundaries. Uploads are rejected when OCR finds no text or the language is ambiguous.

Existing documents keep their stored passages. When the chunking protocol changes, remove the existing document in Library and upload the original PDF again so MongoDB stores the new windows; the next retrieval then rebuilds FAISS automatically. Compare any critical quoted text against the PDF page, since citation validation checks the stored OCR transcript.

## Setup

Install Python 3.13 before setting up the project. On macOS, use `brew install python@3.13`. For an existing checkout, recreate `.venv` with Python 3.13 and keep your existing `.env`.

```bash
git clone https://github.com/antonsoss/veridossier.git
cd veridossier
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps -e .
test -f .env || cp .env.example .env
```

Install the frontend dependencies:

```bash
cd frontend
npm ci
cd ..
```

Start MongoDB:

```bash
colima start
docker compose up -d mongodb
```

## Run the VeriDossier workflow

1. Prepare local model artifacts.
2. Start MongoDB, FastAPI, and Angular.
3. Upload PDFs in Library.
4. Ask a question in Ask.
5. Review answers, citation chips, exact quotes, documents, pages, and timings.

Run the sanitized evaluation suite:

```bash
.venv/bin/python evals/run_evaluation.py
```

The runner uses `evals/questions.jsonl`, `evals/expected-evidence.jsonl`, and `evals/unanswerable-questions.jsonl`. It stores no raw query text by default, writes an ignored JSON report under `evals/results/`, and saves the same sanitized report to MongoDB `evaluation_runs`.

## Run the VeriDossier application

The application has four views:

1. **Library** — upload, inspect, and delete local PDFs.
2. **Ask** — retrieve evidence and generate a locally validated answer.
3. **Compare** — inspect agency-specific evidence in one structured table.
4. **About** — project context and author link.

### Interface design system

The Angular interface uses the Antonio Sosa Brand System: semantic colour tokens, self-hosted Inter and JetBrains Mono fonts, AS Shell logo assets, accessible focus states, and locally served favicon assets.

Start FastAPI:

```bash
.venv/bin/uvicorn veridossier.api.main:app --reload --port 8000
```

Start Angular:

```bash
cd frontend
npm start
```

Open `http://localhost:4200`. API docs are available at `http://localhost:8000/docs`.

## Deployment

VeriDossier is currently optimized for a local zero-egress demo. A production version would package Angular, FastAPI, MongoDB, FAISS, the PaddleOCR worker, model artifacts, and llama.cpp inside a controlled private environment with outbound runtime networking blocked.

### API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/system/status` | UI system status |
| `POST` | `/api/documents` | Upload PDF |
| `GET` | `/api/documents` | List documents |
| `GET` | `/api/documents/{id}` | Read document detail |
| `DELETE` | `/api/documents/{id}` | Delete document |
| `POST` | `/api/search` | Retrieve evidence |
| `POST` | `/api/questions` | Generate validated answer |
| `POST` | `/api/comparisons` | Compare agency-specific evidence |
| `GET` | `/api/evidence/{chunk_id}` | Read evidence chunk |

## Reproducible evidence contract

MongoDB remains the authoritative source for passages. FAISS is rebuildable. Qwen receives only a bounded local evidence packet and quote options. Every answer must validate against a supplied chunk and exact quote; otherwise VeriDossier falls back to a validated extractive answer or abstains.

## Zero-egress verification

The backend rejects non-loopback hosts when local-runtime mode is enabled, serves restrictive security headers, verifies MongoDB is local, confirms runtime model auto-downloads are disabled, and reports whether document hashes and model checksums are recorded. The Angular app uses relative `/api` calls and bundled local assets only.

For the offline demo, prepare models once, start MongoDB/FastAPI/Angular, disconnect Wi-Fi, then verify Library, Ask, Compare, citations, and the sidebar privacy status still work.

Run checks:

```bash
.venv/bin/pytest
cd frontend
npm test
npm run build
```

## Application scope

VeriDossier is an AI portfolio MVP, not a production regulatory decision system. It should not be used as legal, medical, regulatory, quality, clinical, or compliance advice.

## AI assistance disclosure

_I used AI as an engineering productivity tool for brainstorming, troubleshooting, and documentation, while remaining responsible for all technical decisions, implementation, testing, validation, and conclusions._

## Licence

No licence file has been added yet. Add a licence before distributing or reusing this project publicly.
