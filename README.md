# VeriDossier

Ask questions about regulatory PDFs and inspect the source page for each answer. On macOS, start both terminals in the cloned repository directory. These steps use [Homebrew](https://brew.sh/).

## 1. Install Docker and start Colima

```bash
brew install docker docker-compose colima
colima start
test -f .env || cp .env.example .env
```

For a new database, set the same password in `MONGO_ROOT_PASSWORD` and `VERIDOSSIER_MONGODB_URI` in `.env`, then start MongoDB.

```bash
docker-compose up -d mongodb
```

## 2. Install PaddleOCR

Run once while online to install the Python dependencies and download the OCR and retrieval models.

```bash
brew install python@3.13
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python src/veridossier/ingestion/paddleocr_worker.py --prepare
.venv/bin/python tools/prepare_embedding_model.py
```

## 3. Start the backend

In **terminal 1**, load the local Qwen model and leave FastAPI running.

```bash
brew install llama.cpp  # first run
export VERIDOSSIER_GENERATION_MODEL_PATH=models/qwen3-1.7b-q4_k_m.gguf
test -s "$VERIDOSSIER_GENERATION_MODEL_PATH" || curl -fL --remove-on-error \
  -o "$VERIDOSSIER_GENERATION_MODEL_PATH" \
  https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-Q4_K_M.gguf
.venv/bin/uvicorn veridossier.api.main:app --host 127.0.0.1 --port 8000
```

The health response should show `"mongodb":"connected"`. [API health](http://127.0.0.1:8000/api/health) · [API docs](http://127.0.0.1:8000/docs)

## 4. Start the UI

In **terminal 2**, use Node.js 24.18.0 with its bundled npm. [macOS installer](https://nodejs.org/dist/v24.18.0/node-v24.18.0.pkg)

```bash
cd frontend
npm ci  # first run or after package-lock.json changes
npm start -- --host 127.0.0.1
```

Upload a PDF in **Library**, then ask a question in **Ask**. [Open VeriDossier](http://127.0.0.1:4200)

Generation, retrieval, citation checks and end-to-end API evaluations are in the [VeriDossier experiment notebook](notebooks/veridossier_bilingual_experiments.ipynb).

<details>
<summary>Research hypothesis and results</summary>

We hypothesize that enabling page-level citation checks in VeriDossier’s local Qwen3-1.7B RAG system reduces the proportion of answers containing unsupported claims and increases correct abstentions when Health Canada product monographs lack the requested information. We test whether this benefit holds in both English and French, and how often the checks also reject a fully supported answer.

**PDF extraction and retrieval.** VeriDossier reads embedded text from text-only pages and uses local PaddleOCR for scans, pages containing images, or pages with unreadable text. For English and French alike, it splits each page into passages of up to 300 multilingual E5 tokens with 60-token overlap. Hybrid search returns the top five passages per query. Re-ingest existing documents to apply extraction or chunking changes.

**Generation pilot (v5).** On 16 fixed-evidence questions, Qwen produced 16/16 valid JSON responses, validated citations for 8/8 answerable cases and abstained on 8/8 unsupported cases. It copied 7/8 raw quotes exactly. Median latency was 3,236.5 ms, maximum latency was 7,145 ms and peak child RSS was 1,845.36 MiB. The offline run observed no non-loopback connections. [Frozen model checksum and settings](config/generation-pilot.freeze.json)

**Bilingual replay and rerun (v6).** The original language score covered only answerable cases and missed four French abstentions displayed in English. The revised check scores displayed answers, claims and abstentions in each language. Quotations retain their source language.

| Expected language | Correct routing | Raw answer in language | Displayed answer in language | Displayed abstention in language |
| --- | ---: | ---: | ---: | ---: |
| English | 8/8 | 4/4 | 4/4 | 4/4 |
| French | 8/8 | 0/4 | 4/4 | 4/4 |

All four raw French answers began with `Yes,`, which the service removed before display.

**Prompt and citation experiments.** A direct-opening prompt raised raw French compliance to 3/4 but reduced answerable pilot questions answered from 8/8 to 6/8. Both prompts answered 3/4 answerable confirmation questions. The current prompt was retained. Citation checks changed 0/16 displayed pilot responses. Blinded review on matched held-out English/French questions is still needed to evaluate factual support.

_I used AI as an engineering productivity tool for brainstorming, troubleshooting, and documentation, while remaining responsible for all technical decisions, implementation, testing, validation, and conclusions._

</details>
