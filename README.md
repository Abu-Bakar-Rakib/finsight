# FinSight — Evidence-Grounded Financial Reasoning Engine

**Problem:** Financial document chatbots retrieve paragraphs but fail at
numerical reasoning and invent plausible numbers. FinSight retrieves
evidence, generates an executable calculation program with a fine-tuned
model, runs it in a safe deterministic executor, and returns the answer
with its evidence and reasoning trace. The model never does arithmetic
in free text.

> Research/educational prototype on the FinQA benchmark. Not financial
> advice, not an investment tool.

## Architecture

```
Question + financial report (text + table)
        │
        ▼
BM25 evidence retrieval        retrieval.py   (pure Python, no deps)
        │  top-5 text/table evidence
        ▼
FLAN-T5-base + LoRA            train_kaggle.py (Kaggle T4)
        │  generates FinQA program, e.g.
        │  subtract(125, 100), divide(#0, 100), multiply(#1, const_100)
        ▼
Safe numerical executor        executor.py    (whitelist parser, no eval)
        │
        ▼
Answer + evidence + trace      app.py (FastAPI /ask /health)
                               streamlit_app.py (demo UI)
```

## What's real in v1 (and what is not yet)

Real, tested code:
- `executor.py` — safe parser/interpreter for the actual FinQA DSL
  (`add/subtract/multiply/divide/exp/greater/table_max/table_min/
  table_sum/table_average`, `const_100`-style constants, `#0` step
  references, `%`, accounting negatives like `$ -6129 ( 6129 )`).
  Syntax verified against the official FinQA dev split (883 examples).
- `retrieval.py` — Okapi BM25 over text sentences + serialized table
  rows, FinQA-style evidence ids (`text_i` / `table_i`), Recall@k.
- `data.py` — FinQA download/load with original train/dev/test splits
  preserved (6,251 / 883 / 1,147), model-input serialization.
- `evaluate.py` — execution/answer accuracy, program exact match,
  invalid program rate, evidence Recall@5, failure categories
  (retrieval / invalid program / wrong operation / wrong operand /
  execution), E1–E4 baseline structure.
- `app.py` / `streamlit_app.py` — demo that is **honest about model
  state**: with no trained adapter it shows evidence only and says
  `model_not_trained`; it never invents an answer.

Measured on the real FinQA dev split (883 examples, 2026-12-15):
- Executor sanity: gold programs execute to gold `exe_ans` **883/883
  (100%)**, invalid rate 0. This validates the executor, not a model.
- BM25 evidence **Recall@5 = 0.846** (retrieval only, no model).

Trained 2026-12-15 on Kaggle T4 (5 epochs, eval_loss 2.909 -> 2.243):
- Dev execution/answer accuracy **0.1393** (883 examples), program exact
  match 0.1212, invalid program rate 0.0294, evidence Recall@5 0.846.
- Failure breakdown: wrong operation 484, wrong operand 227,
  retrieval failure 48, invalid program 1. See `results/dev_summary.json`.
- Honest read: v1 model is weak; retrieval and executor are solid,
  program generation is the bottleneck. Next: larger base / more epochs /
  constrained decoding, measured against this baseline.

## Quick start (weak laptop, zero install for core)

```bash
cd finsight
python -m pytest tests/ -q        # if pytest available
python app.py                      # stdlib server on :8000, no install
# then open http://127.0.0.1:8000/  -> visual demo page (Run FinSight button)
# API: GET /health, POST /ask
# optional nicer demo:
pip install fastapi uvicorn streamlit
uvicorn app:app --port 8000
streamlit run streamlit_app.py
```

Try the executor directly:

```python
from executor import execute_program
execute_program("subtract(193.5, const_100), divide(#0, const_100)").answer
# 0.935
```

## Kaggle training (exact next step)

1. Kaggle → New Notebook → Settings: **Accelerator GPU T4 x2** (one T4
   is enough), **Internet ON**.
2. Upload `finsight.zip` (or clone your GitHub repo), then in a cell:

```python
!unzip -o finsight.zip && cd finsight
!pip install -q transformers peft accelerate datasets sentencepiece
!python train_kaggle.py --download --limit 200 --epochs 1   # smoke test first
!python train_kaggle.py --epochs 5 --output-dir /kaggle/working/finsight-lora
!python train_kaggle.py --evaluate --adapter /kaggle/working/finsight-lora --split dev --out dev_report.json
```

3. Download `finsight-lora/` + `dev_report.json` from Kaggle output.
4. Locally: `FINSIGHT_ADAPTER=/path/to/finsight-lora streamlit run streamlit_app.py`

Training config: FLAN-T5-base, LoRA rank 8 / alpha 16 / dropout 0.05,
target `q,v`, lr 1e-4, batch 4 × grad-accum 4, 5 epochs, input 768,
output 128, fp16. Input = question + BM25 top-5 evidence; target = gold
FinQA program.

## Evaluation plan (E1–E4, same held-out split)

| ID | System | Purpose |
|----|--------|---------|
| E1 | FLAN-T5-base zero-shot | base-model baseline |
| E2 | Fine-tuned, full context | fine-tuning impact |
| E3 | BM25 + fine-tuned | retrieval contribution |
| E4 | BM25 + fine-tuned + executor + verifier | full FinSight |

Metrics: execution accuracy, answer accuracy, program exact match,
evidence Recall@5, invalid program rate, latency, plus failure analysis
on ≥50 wrong test examples. Sanity check first:
`python evaluate.py --split dev --predictor gold` must score ~100%
execution accuracy — if not, the harness/executor is wrong, not the model.
`--predictor retrieval` measures Recall@5 alone.

## 4-week plan

- **Week 1:** data pipeline, BM25, executor, baselines, eval harness ✅ (v1)
- **Week 2:** LoRA fine-tune on Kaggle, dev evaluation, error analysis
- **Week 3:** FastAPI hardening, E1–E4 comparison table, failure report
- **Week 4:** Streamlit deploy (Community Cloud), GitHub README with
  measured metrics + architecture diagram, 2-min demo video
- Optional Week 5: real annual-report PDF ingestion

## Honest limitations

- FinQA is a benchmark of S&P 500 reports (2015–2019 era), not live
  Bangladeshi company filings; generalization must be tested, not assumed.
- BM25 is lexical — it misses paraphrased evidence; dense retrieval is
  a Week 3+ upgrade, measured against the BM25 Recall@5 baseline.
- Evidence-id alignment with FinQA `gold_inds` is approximate for text
  (pre/post-text indexing differs across releases); table ids align
  (table_1 = first data row). Recall numbers should be reported with
  this caveat.
- FLAN-T5-base is small; expect program-generation errors on multi-step
  questions. That is what the invalid-program rate + failure analysis
  are for.
- Streamlit Community Cloud free tier (~2.7 GB RAM): test adapter
  inference memory before promising a public demo; CPU inference of
  FLAN-T5-base is feasible but slow.

## Files

| File | Purpose |
|------|---------|
| `executor.py` | Safe FinQA program executor |
| `retrieval.py` | BM25 evidence retrieval |
| `data.py` | FinQA download/load/serialize |
| `train_kaggle.py` | LoRA training + adapter evaluation (Kaggle) |
| `evaluate.py` | Metrics, baselines, failure analysis |
| `app.py` | FastAPI `/ask` `/health` (+ stdlib fallback) |
| `streamlit_app.py` | Demo UI |
| `examples/sample_report.json` | Illustrative demo sample (labeled) |
| `tests/` | Executor / retrieval / data / evaluate / app tests |

Dataset: FinQA, Chen et al., EMNLP 2021 — https://github.com/czyssrs/FinQA
(downloaded at runtime to `data/`, git-ignored, never committed).
