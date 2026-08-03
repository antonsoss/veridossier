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
src/veridossier/
├── domain/       Shared document, passage, citation, and answer models
├── ingestion/    PDF extraction, cleaning, chunking, and manifests
├── storage/      MongoDB persistence and indexes
├── retrieval/    Lexical, semantic, and hybrid search
├── generation/   Local-model prompting and answer generation
├── evidence/     Citation validation and abstention
├── security/     Offline guards, integrity checks, and audit events
├── evaluation/   Retrieval and grounding evaluation
└── ui/           Local user interface
```

Sensitive documents, extracted text, embeddings, model files, and audit logs are excluded from Git.

## Status

Initial MVP scaffold. Dependencies and implementation will be added incrementally as each vertical slice is built and tested.
