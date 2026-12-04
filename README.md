# VeriDossier

> **Which RAG settings give English and French similarly strong answers?**

**On held-out questions, VeriDossier gave complete, supported answers in the requested language on 11/19 English and 6/19 French questions.** Qwen3-1.7B Q4_K_M with fixed chunks and Reciprocal Rank Fusion (RRF) was the only grid setting that met the development criteria. The study did not establish equally strong bilingual performance.

VeriDossier answers questions locally using retrieval-augmented generation (RAG) and cites pages from Health Canada drug monographs. A persistent gap in answer quality could disadvantage readers who use one of Canada’s two official languages. [Canadian Charter, section 16(1)](https://laws-lois.justice.gc.ca/eng/const/page-12.html)

[Study notebook](notebooks/bilingual_settings_lab.ipynb) · [Held-out results](#held-out-results) · [Run the app](#run-the-app-on-macos) · [Run the notebook](#compare-english-and-french-answers)

## 1. Grid Search

We tested two Qwen models (1.7B and 4B) with two chunking methods (fixed and sentence-based). Both models received the same five passages for each method. We built English–French question pairs from 16 Health Canada monographs. Four medications supplied 10 development pairs and four other medications supplied 30 held-out pairs. [Question bank](evals/bilingual-monographs.jsonl) · [Source editions](corpus/manifest.csv)

<a id="development-results"></a>

## 2. Benchmarking Test — development results

ChatGPT graded 80 shuffled answers with the settings hidden (**LLM-as-a-judge**). Coverage is the share of answerable questions with a complete, supported answer in either language. The five-percentage-point target applies to the gap in this coverage measure between English and French questions. With fixed chunks, moving from 1.7B to 4B raised factual coverage on French questions from 3/6 to 5/6. Complete answers written in French fell from 3/6 to 1/6, and correct French abstentions fell from 3/4 to 2/4. [Development results and classification metrics](notebooks/bilingual_settings_lab.ipynb#development-results) · [Ratings](evals/model-chunking-review/chatgpt-ratings.csv)

**We kept RRF as the default because adding BGE gave no gain in complete French answers** (3/6 with either setting). Starting from the same 50 candidates per question, BGE ranked French passages higher (MRR@5 rose from 0.625 to 0.750) and raised complete English answers from 5/6 to 6/6. Passage scores in the original review worksheet could reveal the setting. [Follow-up reranking experiment](notebooks/bilingual_settings_lab.ipynb#reranking)

## 3. Prompt and citation experiments

With verified passages, the original and checklist prompts each produced complete answers on 2/3 English and 0/3 French questions. For French VENTOLIN, the citation prompt alone produced no answer. Giving Qwen a separate source quote for each requested fact let it cite both. Removing the counter sentence led to a wrong claim, so the change stayed experimental. [Prompt comparison](evals/prompt-comparison/results.json) · [Citation experiment](evals/ventolin-citations.json)

## 4. Champion Test

Of the four Grid Search settings, only **Qwen3-1.7B Q4_K_M with fixed chunks and RRF** preserved baseline coverage and correct abstentions in each language without increasing unsupported claims or errors. We froze it before the held-out test. It used 300-token chunks, 60-token overlap, five passages, the original prompt and citation checks, temperature 0.2, a 4,096-token context, a 512-token output limit and seed 42. [Frozen setting](evals/held-out/frozen.json)

<a id="held-out-results"></a>
<a id="held-out-evaluation-plan"></a>

## 5. Held-out test — final results

ChatGPT graded 120 shuffled outputs with the system labels hidden. Both systems received 19 answerable and 11 unanswerable questions per language. The gap is English minus French in percentage points (pp). Each 95% confidence interval (CI) keeps the translation pairs together. [Graded answers](evals/held-out/chatgpt-ratings.csv)

| System | Measure | English | French | EN−FR (pp) | Paired 95% CI (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| RAG | Complete answers in the requested language | 11/19 | 6/19 | +26.3 | −5.3 to +57.9 |
| RAG | Complete, supported answers | 11/19 | 10/19 | +5.3 | −26.3 to +36.8 |
| RAG | Correct abstentions | 7/11 | 5/11 | +18.2 | −27.3 to +54.5 |
| Qwen only | Complete answers in the requested language | 1/19 | 0/19 | +5.3 | 0.0 to +15.8 |
| Qwen only | Complete, supported answers | 1/19 | 1/19 | 0.0 | −15.8 to +15.8 |
| Qwen only | Correct abstentions | 1/11 | 1/11 | 0.0 | −27.3 to +27.3 |

Both versions received a complete, supported answer in their requested languages on **3/19 pairs**. Allowing answers in either language raised this to 6/19 pairs. The paired intervals measure variation across questions from four held-out medications. The study used one generation seed and one AI judge.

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

## Run the app on macOS

FastAPI uses the notebook’s frozen settings by default. It checks the local Qwen weights against the frozen SHA-256 and uses the same E5 revision for chunking and vector search. Angular shows the active ranking and passage limit under **Local processing**. [Frozen setting](evals/held-out/frozen.json)

Start both terminals in the repository root. Install the dependencies and download the models once while online. [Homebrew](https://brew.sh/)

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

### Backend and UI

In **terminal 1**, start FastAPI with the local Qwen model. The health check should show `"mongodb":"connected"`. [API health](http://127.0.0.1:8000/api/health) · [API docs](http://127.0.0.1:8000/docs)

```bash
brew install llama.cpp  # first run
test -s models/qwen3-1.7b-q4_k_m.gguf || curl -fL --remove-on-error \
  -o models/qwen3-1.7b-q4_k_m.gguf \
  https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-Q4_K_M.gguf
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

## Compare English and French answers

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

I used AI assistance for engineering, question drafting, source checks and scoring. I am responsible for the final review and conclusions.
