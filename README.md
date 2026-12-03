# VeriDossier

**Ultimate goal**

> **Which RAG settings give English and French similarly strong answers?**

**Why this matters in Canada.** English and French are Canada’s official languages. A reader should be able to ask the same medication question in either language and get an equally reliable answer. If an assistant consistently leaves out a fact in French that it gives in English, even when both monographs contain it, French-speaking readers have to do extra work to get the same information. That risk of language-based discrimination motivates the paired evaluation. [Canadian Charter of Rights and Freedoms, section 16(1)](https://laws-lois.justice.gc.ca/eng/const/page-12.html)

VeriDossier answers questions about regulatory PDFs locally and shows the cited pages. The study looks for a single configuration that gives complete, supported answers in both languages and correctly declines questions the monographs cannot answer. [Bilingual settings lab](notebooks/bilingual_settings_lab.ipynb) · [Development results](#development-results) · [Held-out evaluation plan](#held-out-evaluation-plan)

On macOS, start both terminals in the cloned repository directory. These steps use [Homebrew](https://brew.sh/).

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

## Compare English and French answers

The Jupyter lab calls the application’s ingestion, search, Ask and citation services directly. Complete the MongoDB and model setup above, then launch the lab from the repository root. The first two commands are one-time connected setup steps. [Open the notebook](notebooks/bilingual_settings_lab.ipynb)

```bash
.venv/bin/python -m pip install jupyterlab==4.6.6
.venv/bin/python tools/bilingual_study.py --restore-pdfs
.venv/bin/jupyter lab notebooks/bilingual_settings_lab.ipynb
```

Use the repository’s Python 3.13 kernel. The lab checks each source PDF against its manifest hash and checks the annotated evidence against the original pages. Changing chunk size or overlap builds a separate MongoDB workspace and FAISS index from the cached page text. Run files, timings, blinded rating sheets and configuration freezes are saved locally under `runtime_data/bilingual-study/`.

| Split | Medications | Matched intents | Answerable / unanswerable per language |
| --- | --- | ---: | ---: |
| Development | ELIQUIS, VENTOLIN HFA, EpiPen, NARCAN NASAL SPRAY | 10 | 6 / 4 |
| Held out | CIPRALEX, JANUVIA, LIPITOR, SHINGRIX | 30 | 19 / 11 |

The benchmark contains **80 queries across 16 Health Canada monographs**. Each English/French pair asks for the same facts. Answerable pairs have a shared grading rubric and evidence anchors specific to each edition. Unanswerable pairs explain what is missing from the corpus. All PDFs are indexed. Both translations and every question about a medication stay in one split. Four medications appeared in earlier pilots, so all four belong to development. [Question bank](evals/bilingual-monographs.jsonl) · [Edition manifest](corpus/manifest.csv)

## Development results

**Reference configuration.** Local Qwen3-1.7B Q4_K_M, non-thinking mode, 4,096 context tokens, up to 512 output tokens, temperature 0.2 and seed 42. The application combines multilingual E5/FAISS and MongoDB text rankings, using 300-token page-bounded chunks, 60-token overlap and five retrieved passages. The lab also implements an Okapi BM25 retrieval control on the same chunks. [Frozen pilot settings](config/generation-pilot.freeze.json)

Seven answer configurations produced 140 development outputs. These counts are a preliminary, unblinded AI review of the displayed answers and claims against the frozen monographs. A complete answer contains every required fact and has no unsupported addition. A correct abstention explicitly declines an unanswerable question without offering a substantive answer.

| Change from reference | Complete EN / 6 | Complete FR / 6 | Correct abstentions EN / 4 | Correct abstentions FR / 4 |
| --- | ---: | ---: | ---: | ---: |
| Reference | 5 | 3 | 4 | 3 |
| Temperature 0 | 5 | 3 | 4 | 3 |
| BM25 retrieval | 3 | 3 | 3 | 3 |
| Search both editions of the named product | 4 | 3 | 4 | 2 |
| Search the named product in the inferred question language | 3 | 2 | 3 | 3 |
| Retrieve three passages | 5 | 2 | 4 | 4 |
| 180-token chunks, 36-token overlap | 4 | 3 | 4 | 3 |

BM25 reached equal answer coverage as English fell from 5/6 to 3/6. Its English denominator includes one generation error. Restricting hybrid search to the named product raised matching-edition page Hit@5 from 4/6 to 5/6 in **each** language, while French answer coverage stayed at 3/6. The reference remains the starting point for the next prompt test. [Experiment notebook and recorded results](notebooks/bilingual_settings_lab.ipynb)

## Held-out evaluation plan

**Status on December 2, 2026.** The 60 held-out queries have source annotations. Final configuration selection, held-out generation and held-out scoring are pending.

1. **Diagnose the development misses.** Give Qwen the verified source passage for ARISTOTLE enrolment and VENTOLIN inhaler capacity and counter presence. Compare its answer with ordinary retrieval. On the same development pairs, test a prompt that asks for every requested fact and preserves population, units and negation.
2. **Review and freeze.** Rate shuffled development outputs with configuration and seed hidden. An eligible candidate must preserve or improve coverage and correct abstention in each language, with no increase in unsupported-claim rate or execution errors. Maximize the lower language’s coverage, then minimize the absolute EN–FR coverage gap, then prefer lower median latency. Freeze one configuration for both languages before opening test outputs.
3. **Run the held-out questions once per planned seed.** Compare the frozen RAG configuration with the same Qwen model answering from memory. Seed 42 gives 60 queries × 2 conditions = 120 outputs. If time permits, specify seeds 17, 42 and 73 before testing (360 outputs total). Citation-check replay is a secondary analysis. The earlier fixed-evidence pilot is available below.
4. **Report the paired outcomes.** Give coverage out of 19 answerable queries and correct abstention out of 11 unanswerable queries per language and seed. Report unsupported claims, false refusals, language compliance, errors and citation support separately. For each primary outcome show the signed English-minus-French gap and a paired 95% bootstrap interval, keeping translations and seed repeats together. Repeat the interval calculation by medication as a sensitivity check. The working coverage-gap target is at most five percentage points in absolute value. An equal score can still mean poor answers in both languages. Four held-out medications limit any claim of equivalence.

<details>
<summary>Earlier fixed-evidence generation pilot and citation checks</summary>

The earlier pilot tested structured generation, answer language and the effect of citation validation with supplied evidence. Its counts refer to that pilot fixture. [Pilot and citation ablation notebook](notebooks/veridossier_bilingual_experiments.ipynb)

**Generation pilot (v5).** On 16 fixed-evidence questions, Qwen produced 16/16 valid JSON responses, validated citations for 8/8 answerable cases and abstained on 8/8 unsupported cases. It copied 7/8 raw quotes exactly. Median latency was 3,236.5 ms, maximum latency was 7,145 ms and peak child RSS was 1,845.36 MiB. The offline run observed no non-loopback connections. [Frozen model checksum and settings](config/generation-pilot.freeze.json)

**Bilingual replay and rerun (v6).** The original language score covered only answerable cases and missed four French abstentions displayed in English. The revised check scores displayed answers, claims and abstentions in each language. Quotations retain their source language.

| Expected language | Correct routing | Raw answer in language | Displayed answer in language | Displayed abstention in language |
| --- | ---: | ---: | ---: | ---: |
| English | 8/8 | 4/4 | 4/4 | 4/4 |
| French | 8/8 | 0/4 | 4/4 | 4/4 |

All four raw French answers began with `Yes,`, which the service removed before display.

**Prompt and citation experiments.** A direct-opening prompt raised raw French compliance to 3/4 but reduced answerable pilot questions answered from 8/8 to 6/8. Both prompts answered 3/4 answerable confirmation questions. The current prompt was retained. Citation checks changed 0/16 displayed pilot responses.

</details>

I used AI assistance for engineering, drafting matched questions, checking source anchors and the preliminary development ratings. I am responsible for the final review and conclusions.
