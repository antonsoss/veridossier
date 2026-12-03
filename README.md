# VeriDossier

> **Which RAG settings give English and French similarly strong answers?**

VeriDossier answers questions locally using retrieval-augmented generation (RAG) and cites pages from Health Canada drug monographs. A persistent gap in answer quality could disadvantage readers who use one of Canada’s two official languages. [Canadian Charter, section 16(1)](https://laws-lois.justice.gc.ca/eng/const/page-12.html)

**Qwen3-1.7B Q4_K_M with fixed chunks and hybrid retrieval won the Champion Test for both languages.** On held-out questions, it gave complete, supported answers in the requested language on **11/19 English** and **6/19 French** questions.

[Study notebook](notebooks/bilingual_settings_lab.ipynb) · [Held-out results](#held-out-results) · [Run the app](#run-the-app-on-macos) · [Run the notebook](#compare-english-and-french-answers)

## 1. Grid Search

We tested all four combinations of Qwen3-1.7B or Qwen3-4B with fixed or sentence-based chunks. Both models received the same five passages for each chunking method. The benchmark pairs English and French questions across 16 monographs. Four medications supplied 10 development pairs. Four different medications supplied 30 held-out pairs. [Question bank](evals/bilingual-monographs.jsonl) · [Source editions](corpus/manifest.csv)

<a id="development-results"></a>

## 2. Benchmarking Test — development results

ChatGPT acted as an **LLM-as-a-judge**, grading 80 shuffled responses with settings hidden. With fixed chunks, moving from 1.7B to 4B improved French coverage from 3/6 to 5/6 complete answers, while correct French abstentions fell from 3/4 to 2/4. The notebook reports retrieval metrics (recall@5 and MRR@5) and classification metrics for answering or abstaining (confusion matrix, precision, recall and F1). [Development results](notebooks/bilingual_settings_lab.ipynb#development-results) · [Ratings](evals/model-chunking-review/chatgpt-ratings.csv)

## 3. Prompt and citation experiments

On three answerable development pairs with verified passages, both prompts gave complete answers on 2/3 English and 0/3 French questions. In a separate French VENTOLIN test, a citation prompt with one quote option per question part let Qwen cite both facts. Without the counter sentence, it gave the wrong answer. [Prompt comparison](evals/prompt-comparison/results.json) · [Citation experiment](evals/ventolin-citations.json)

## 4. Champion Test

Only the 1.7B fixed-chunk setting preserved baseline coverage and correct abstentions in both languages without increasing unsupported claims or errors. We froze the original prompt, citation checks, 300-token chunks, 60-token overlap, hybrid retrieval with the top five passages, temperature 0.2, a 4,096-token context, a 512-token output limit and seed 42. [Frozen setting](evals/held-out/frozen.json)

<a id="held-out-results"></a>
<a id="held-out-evaluation-plan"></a>

## 5. Held-out test — final results

ChatGPT graded 120 shuffled outputs from the champion and the same Qwen model without retrieval. Each language had 19 answerable questions and 11 that required abstention. Gaps are English minus French in percentage points. The paired 95% confidence intervals keep each translation pair together. [Graded answers](evals/held-out/chatgpt-ratings.csv)

| System | Measure | English | French | EN−FR (pp) | Paired 95% CI (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| RAG | Complete, supported answers | 11/19 | 10/19 | +5.3 | −26.3 to +36.8 |
| RAG | Complete answers in the requested language | 11/19 | 6/19 | +26.3 | −5.3 to +57.9 |
| RAG | Correct abstentions | 7/11 | 5/11 | +18.2 | −27.3 to +54.5 |
| Qwen without retrieval | Complete, supported answers | 1/19 | 1/19 | 0.0 | −15.8 to +15.8 |
| Qwen without retrieval | Complete answers in the requested language | 1/19 | 0/19 | +5.3 | 0.0 to +15.8 |
| Qwen without retrieval | Correct abstentions | 1/11 | 1/11 | 0.0 | −27.3 to +27.3 |

The RAG coverage gap was 5.3 points. Requiring the requested language widened it to 26.3 points. The intervals are too wide to establish performance within the five-point target. [Final results and error analysis](notebooks/bilingual_settings_lab.ipynb#final-results)

## Run the app on macOS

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

### Backend and UI

In **terminal 1**, start FastAPI with the local Qwen model. The health check should show `"mongodb":"connected"`. [API health](http://127.0.0.1:8000/api/health) · [API docs](http://127.0.0.1:8000/docs)

```bash
brew install llama.cpp  # first run
export VERIDOSSIER_GENERATION_MODEL_PATH=models/qwen3-1.7b-q4_k_m.gguf
test -s "$VERIDOSSIER_GENERATION_MODEL_PATH" || curl -fL --remove-on-error \
  -o "$VERIDOSSIER_GENERATION_MODEL_PATH" \
  https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-Q4_K_M.gguf
.venv/bin/uvicorn veridossier.api.main:app --host 127.0.0.1 --port 8000
```

In **terminal 2**, start the UI with Node.js 24.18.0 and its bundled npm. Upload a PDF in **Library**, then ask a question in **Ask**. [macOS installer](https://nodejs.org/dist/v24.18.0/node-v24.18.0.pkg) · [Open VeriDossier](http://127.0.0.1:4200)

```bash
cd frontend
npm ci  # first run or after package-lock.json changes
npm start -- --host 127.0.0.1
```

## Compare English and French answers

After setting up MongoDB and the local models, run these commands from the repository root. Select the repository’s Python 3.13 kernel in Jupyter. The notebook verifies the source PDFs and saves new runs under `runtime_data/bilingual-study/`.

```bash
.venv/bin/python -m pip install jupyterlab==4.6.6 pysbd==0.3.4
test -s models/qwen3-4b-q4_k_m.gguf || curl -fL --remove-on-error -o models/qwen3-4b-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf
.venv/bin/python tools/bilingual_study.py --restore-pdfs
.venv/bin/jupyter lab notebooks/bilingual_settings_lab.ipynb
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
