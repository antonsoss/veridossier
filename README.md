# VeriDossier

A zero-egress, bilingual retrieval-augmented generation (RAG) system. MIA 5150 · Group 17 · Antonio Sosa.

## Overview

Life sciences teams work with sensitive regulatory documents. VeriDossier lets a reader ask a question in English or French, inspect the cited page, and keep the document, question and answer on the local machine. In Canada, a gap in answer quality could disadvantage readers of one official language. [Canadian Charter, section 16(1)](https://laws-lois.justice.gc.ca/eng/const/page-12.html)

> **Which RAG settings give English and French similarly strong answers?**

[Study notebook](notebooks/bilingual_settings_lab.ipynb) · [Held-out results](#held-out-results) · [Run VeriDossier](#run-veridossier) · [Run the notebook](#compare-english-and-french-answers)

### Course alignment

| Project component | Topics implemented | Related MIA 5150 material |
| --- | --- | --- |
| Evidence and generation prompts | Grounding, citations, abstention and LLM-as-a-judge | Week 7, Prompting, Reasoning and Evaluation |
| Bilingual retrieval | Vector embeddings, dense passage retrieval, keyword search and RRF | Week 8, Memory in LLM Systems and its RAG readings |
| Development and held-out evaluation | Grid Search, Benchmarking Test, Champion Test and error analysis | Prompting and evaluation, Assignment 2 on prompting, alignment and retrieval |

## Current results

**The frozen champion gave complete, supported answers in the requested language on 11/19 English questions and 6/19 French questions.** English led by 26.3 percentage points. This test did not establish equally strong performance.

<a id="development-results"></a>

### Development and champion selection

We tested two Qwen models (1.7B and 4B) with two chunking methods (fixed and sentence-based). Both models received the same five passages for each method. We built English–French question pairs from 16 Health Canada monographs. Four medications supplied 10 development pairs and four other medications supplied 30 held-out pairs. [Question bank](evals/bilingual-monographs.jsonl) · [Source editions](corpus/manifest.csv)

ChatGPT graded 80 shuffled answers with the settings hidden (**LLM-as-a-judge**). Coverage is the share of answerable questions with a complete, supported answer in either language. The five-percentage-point target applies to the gap in this coverage measure between English and French questions. With fixed chunks, moving from 1.7B to 4B raised factual coverage on French questions from 3/6 to 5/6. Complete answers written in French fell from 3/6 to 1/6, and correct French abstentions fell from 3/4 to 2/4. [Development results and classification metrics](notebooks/bilingual_settings_lab.ipynb#development-results) · [Ratings](evals/model-chunking-review/chatgpt-ratings.csv)

**We kept RRF as the default because adding BGE gave no gain in complete French answers** (3/6 with either setting). Starting from the same 50 candidates per question, BGE ranked French passages higher (MRR@5 rose from 0.625 to 0.750) and raised complete English answers from 5/6 to 6/6. Passage scores in the original review worksheet could reveal the setting. [Follow-up reranking experiment](notebooks/bilingual_settings_lab.ipynb#reranking)

With verified passages, the original and checklist prompts each produced complete answers on 2/3 English and 0/3 French questions. For French VENTOLIN, the citation prompt alone produced no answer. Giving Qwen a separate source quote for each requested fact let it cite both. Removing the counter sentence led to a wrong claim, so the change stayed experimental. [Prompt comparison](evals/prompt-comparison/results.json) · [Citation experiment](evals/ventolin-citations.json)

Of the four Grid Search settings, only **Qwen3-1.7B Q4_K_M with fixed chunks and RRF** preserved baseline coverage and correct abstentions in each language without increasing unsupported claims or errors. We froze it before the held-out test. It used 300-token chunks, 60-token overlap, five passages, the original prompt and citation checks, temperature 0.2, a 4,096-token context, a 512-token output limit and seed 42. [Frozen setting](evals/held-out/frozen.json)

<a id="held-out-results"></a>
<a id="held-out-evaluation-plan"></a>

### Held-out test

ChatGPT graded 120 shuffled outputs with the system labels hidden. Both systems received 19 answerable and 11 unanswerable questions per language. The gap is English minus French in percentage points (pp). Each 95% confidence interval (CI) keeps the translation pairs together. [Graded answers](evals/held-out/chatgpt-ratings.csv)

| System | Measure | English | French | EN−FR (pp) | Paired 95% CI (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| RAG | Complete answers in the requested language | 11/19 | 6/19 | +26.3 | −5.3 to +57.9 |
| RAG | Complete, supported answers | 11/19 | 10/19 | +5.3 | −26.3 to +36.8 |
| RAG | Correct abstentions | 7/11 | 5/11 | +18.2 | −27.3 to +54.5 |
| Qwen only | Complete answers in the requested language | 1/19 | 0/19 | +5.3 | 0.0 to +15.8 |
| Qwen only | Complete, supported answers | 1/19 | 1/19 | 0.0 | −15.8 to +15.8 |
| Qwen only | Correct abstentions | 1/11 | 1/11 | 0.0 | −27.3 to +27.3 |

For RAG, both the English and French questions received a complete, supported answer in the requested language on **3/19 pairs**. Allowing answers in either language raised this to 6/19 pairs. The paired intervals measure variation across questions from four held-out medications. The study used one generation seed and one AI judge.

Qwen alone answered from memory. VeriDossier also used retrieved passages, a different prompt, citation checks and a fallback that can quote a passage. The comparison measures the combined effect of the full system. [Final results and error analysis](notebooks/bilingual_settings_lab.ipynb#final-results)

### Held-out RAG retrieval and response time

Page recall@5 counts how often the top five passages included a labelled source page. MRR@5 gives more credit for finding it earlier. Both use the 19 answerable questions per language. Response times cover all 30 questions per language. [Saved RAG run](evals/held-out/rag.json)

| Language | Page recall@5 | MRR@5 | Median response time | 95th-percentile response time |
| --- | ---: | ---: | ---: | ---: |
| English | 17/19 | 0.689 | 1.53 s | 2.67 s |
| French | 13/19 | 0.461 | 1.75 s | 2.86 s |

### Runtime checks

On an Apple M5 Max, peak process memory during the held-out replay was **2.90 GiB for English and 2.89 GiB for French** with RAG. Qwen alone peaked at **1.88 GiB** in both languages. These measurements cover Python and llama.cpp and exclude the MongoDB VM.

All eight external connection probes were blocked. Python logged six connections during the replay, all to local MongoDB. [Measurements and connection log](evals/runtime-checks.json) · [Replay instructions](#replay-the-runtime-checks)

### Earlier retrieval and temperature experiments

<details>
<summary>Preliminary results from 140 development outputs (unblinded AI ratings)</summary>

| Change from reference | Complete EN / 6 | Complete FR / 6 | Correct abstentions EN / 4 | Correct abstentions FR / 4 |
| --- | ---: | ---: | ---: | ---: |
| Reference | 5 | 3 | 4 | 3 |
| Temperature 0 | 5 | 3 | 4 | 3 |
| BM25 retrieval | 3 | 3 | 3 | 3 |
| Search both editions of the named product | 4 | 3 | 4 | 2 |
| Search the named product in the inferred question language | 3 | 2 | 3 | 3 |
| Retrieve three passages | 5 | 2 | 4 | 4 |
| 180-token chunks, 36-token overlap | 4 | 3 | 4 | 3 |

</details>

The earlier pilot tested generation and citation validation with fixed evidence. [Pilot notebook](notebooks/veridossier_bilingual_experiments.ipynb)

## Workflow

1. **Ingest.** Upload a PDF. PaddleOCR extracts page text locally. Fixed chunks retain the document and page number.
2. **Retrieve.** Multilingual E5 embeds the question and passages. FAISS ranks passages by vector similarity. MongoDB ranks keyword matches. RRF combines the rankings and returns up to five passages.
3. **Generate and verify.** Qwen reads the passages through llama.cpp. FastAPI checks the cited quotes against the stored page text before returning an answer.
4. **Read and follow up.** Angular shows the answer and evidence. The chat uses the last four exchanges for context. Refreshing the page clears it.

The current app searches both editions using the question’s language for keyword matching. It keeps identifiers such as `ADVANCE-3` together. If a quote is valid but the claim’s wording fails validation, Qwen can restate the fact once using the same source. The revised claim must pass the citation and quantity checks. If verification still fails, the app can try one local keyword reformulation. The results above come from the frozen study, before these changes.

## Repository structure

```text
notebooks/          Study notebook and earlier pilot
evals/              Question bank, frozen settings, ratings and saved results
corpus/             Source manifest and local monograph PDFs
src/veridossier/    FastAPI, ingestion, retrieval, generation and citation validation
frontend/           Angular application
config/             Generation grammar
tools/              Model preparation, corpus loading and experiment scripts
tests/              Automated checks
```

### Interface design system

**Library** lists the PDFs in the workspace. **Ask** displays cited answers, retrieved excerpts and follow-up questions. Typography, icons and brand assets are bundled locally. [Angular pages](frontend/src/app/pages) · [Brand styles](frontend/src/brand/brand.css)

## Data architecture

| Layer | Location | Contents |
| --- | --- | --- |
| Sources | `corpus/manifest.csv` | Source URL, edition, language and checksum for each of the 16 Health Canada monographs. Downloaded PDFs stay local. |
| Document storage | MongoDB and `runtime_data/documents/` | Original uploads, document metadata, page text and chunk IDs. |
| Retrieval | MongoDB and `runtime_data/vector_indexes/` | Keyword index and rebuildable FAISS vector indexes. |
| Models | `models/` | Local OCR, embedding and generation assets. |
| Evaluation | `evals/` and `notebooks/` | Paired questions, saved outputs, blind ratings and reported metrics. |

## Setup

<a id="run-the-app-on-macos"></a>

Run these commands from the repository root on macOS. Install the dependencies and download the models once while online. [Homebrew](https://brew.sh/)

### MongoDB and Python

```bash
brew install docker docker-compose colima
colima start
test -f .env || cp .env.example .env
```

For a new database, use the same password in `MONGO_ROOT_PASSWORD` and `VERIDOSSIER_MONGODB_URI` in `.env`. Start MongoDB, then prepare the OCR and retrieval models.

```bash
docker-compose up -d mongodb
```

```bash
brew install python@3.13
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python src/veridossier/ingestion/paddleocr_worker.py --prepare
.venv/bin/python tools/prepare_embedding_model.py
```

### Optional BGE reranking

RRF is the default. To rerank its top 50 candidates locally, download the pinned model once, set `VERIDOSSIER_RERANKER_ENABLED=true` in `.env`, then restart the backend. Qwen receives the five highest-ranked passages.

```bash
.venv/bin/hf download BAAI/bge-reranker-v2-m3 \
  --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --local-dir models/bge-reranker-v2-m3 \
  model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
```

Prepare llama.cpp and the champion model.

```bash
brew install llama.cpp  # first run
test -s models/qwen3-1.7b-q4_k_m.gguf || curl -fL --remove-on-error \
  -o models/qwen3-1.7b-q4_k_m.gguf \
  https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-Q4_K_M.gguf
```

## Run VeriDossier

In **terminal 1**, start FastAPI. [API health](http://127.0.0.1:8000/api/health) · [API docs](http://127.0.0.1:8000/docs)

```bash
.venv/bin/uvicorn veridossier.api.main:app --host 127.0.0.1 --port 8000
```

In **terminal 2**, start the UI with Node.js 24.18.0 and its bundled npm. Upload a PDF in **Library**, then ask a question in **Ask**. [macOS installer](https://nodejs.org/dist/v24.18.0/node-v24.18.0.pkg) · [Open VeriDossier](http://127.0.0.1:4200)

```bash
cd frontend
npm ci  # first run or after package-lock.json changes
npm start -- --host 127.0.0.1
```

### Load the 16 study monographs

With FastAPI running, run this from the repository root. It adds all eight English–French pairs to the default Library with Health Canada as the agency, the revision date and the source PDF URL. It downloads any missing PDFs, checks their hashes and verifies the detected languages. Rerunning skips editions already in the Library.

```bash
.venv/bin/python -m tools.upload_monographs
```

### Compare English and French answers

The notebook opens with the saved results. To recalculate its tables, use the project’s Python 3.13 environment, restore the source PDFs, and run all cells with the default switches.

```bash
.venv/bin/python -m pip install jupyterlab==4.6.6 pysbd==0.3.4
.venv/bin/python tools/bilingual_study.py --restore-pdfs
.venv/bin/jupyter lab notebooks/bilingual_settings_lab.ipynb
```

To generate new development answers, start MongoDB and prepare the local models for that experiment. The full Grid Search also needs Qwen3-4B. The reranking experiment needs the optional BGE download above.

```bash
test -s models/qwen3-4b-q4_k_m.gguf || curl -fL --remove-on-error -o models/qwen3-4b-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf
```

### Replay the runtime checks

On macOS, start local MongoDB and use the local Qwen3-1.7B model from setup. The replay checks the original embedding snapshot and its relative path. Run these commands from the repository root.

```bash
e5_revision=614241f622f53c4eeff9890bdc4f31cfecc418b3
export VERIDOSSIER_EMBEDDING_MODEL_NAME="models/huggingface/hub/models--intfloat--multilingual-e5-small/snapshots/$e5_revision"
.venv/bin/hf download intfloat/multilingual-e5-small --revision "$e5_revision" --cache-dir models/huggingface/hub \
  model.safetensors modules.json 1_Pooling/config.json config.json sentence_bert_config.json \
  tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
.venv/bin/python -m tools.runtime_checks
```

## Local deployment

To serve Angular and FastAPI from one address, build the UI from `frontend/` with `npm ci` and `npm run build`, then start FastAPI from the repository root. Open the Ask page on port 8000. The API binds to loopback, and the UI loads its assets locally. [Open Ask](http://127.0.0.1:8000/ask)

### API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Check database connectivity and runtime status. |
| `GET`, `POST` | `/api/documents` | List or upload workspace PDFs. |
| `POST` | `/api/search` | Inspect top passages and their ranks. |
| `POST` | `/api/questions` | Ask a question with optional chat history. |
| `GET` | `/api/evidence/{chunk_id}` | Inspect a cited source passage. |

## Reusable question-answering contract

Send a workspace and a question to `/api/questions`. Set `response_language` to `en` or `fr` to choose the answer language. Omit it for automatic selection. The response includes the status, answer, cited claims, retrieved passages and timings.

```json
{"workspace_id": "demo", "question": "Which propellant does the VENTOLIN HFA canister use?", "response_language": "en"}
```

## Application scope

The study covers eight medications, 30 held-out English–French pairs, one generation seed and one AI judge. The app can search for any question in the uploaded library. Evidence may be missing, retrieval may miss a page, or Qwen may fail to support a claim. Readers can inspect the source excerpts in each case.

In a separate live check, both languages identified hip replacement as the surgery studied in ADVANCE-3. The ELIQUIS citations pointed to English page 44 and French page 48. Both languages also identified the VENTOLIN propellant and abstained when asked for the undocumented Ottawa-site median age.

## AI assistance disclosure

*I used AI as an engineering productivity tool for brainstorming, troubleshooting, and documentation, while remaining responsible for all technical decisions, implementation, testing, validation, and conclusions.*

For this study, I also used AI to draft questions and check sources. ChatGPT graded the shuffled answers as an LLM-as-a-judge.

## Licence

This repository does not currently specify a software licence.
