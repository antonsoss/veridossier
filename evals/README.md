# Evaluation datasets

Evaluation questions and expected evidence will live here. Test data must use public regulatory documents or clearly fictional internal material.

## Day 3 retrieval benchmark

`day3_retrieval_questions.json` contains 15 fictional life-sciences questions with manually recorded supporting pages from the generated demo PDFs.

After starting MongoDB and FastAPI, generate and upload the demo PDFs, then run:

```bash
.venv/bin/python evals/run_day3_retrieval_eval.py
```

The Day 3 target is that the expected supporting page appears in the top five retrieved passages for at least 80% of questions. This benchmark checks retrieval only; it does not invoke Qwen or generate answers.
