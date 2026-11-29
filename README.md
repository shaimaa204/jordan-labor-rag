# ⚖️ Jordanian Labor Law Assistant — Arabic RAG

Ask questions about the Jordanian Labor Law in Arabic (Modern Standard or Jordanian dialect) and get grounded answers that **cite the exact article number**.

![Demo: a dialect question about overtime pay is rewritten into formal Arabic, answered with a citation to Article 59, and the retrieved articles are shown](docs/demo.gif)

*A Jordanian-dialect question ("شو نسبة أجر الساعة الإضافية؟") is rewritten into formal legal Arabic, answered from the law with a citation to Article 59, and the retrieved articles are shown with the retriever that found them.*

## Why this project
Arabic legal text is hard for search: spelling variants (أ/ا, ة/ه), diacritics, and users asking in dialect ("شو بصير إذا...") while the law is written in formal Arabic. This project tackles that with Arabic-aware preprocessing, hybrid retrieval, and a measurable evaluation.

## Architecture

```
            ┌──────────────┐
 Law PDF ──►│  Ingestion   │  split by article (المادة N), keep chapter metadata*,
            └──────┬───────┘  split long articles with overlap
                   ▼
        ┌──────────┴──────────┐
        ▼                     ▼
 ┌─────────────┐      ┌──────────────┐
 │ BM25 index  │      │ Dense index  │  multilingual-e5 embeddings
 │ (normalized │      │ (numpy)      │
 │  Arabic)    │      └──────┬───────┘
 └──────┬──────┘             │
        └──────► RRF ◄───────┘   Reciprocal Rank Fusion + explicit-article boost
                  │              (+ optional cross-encoder reranker)
                  ▼
           ┌─────────────┐
           │ LLM (Groq)  │  answer only from context, cite [المادة N],
           └─────────────┘  refuse when the answer isn't in the law
```

\* Chapter headings (الفصل ...) are attached to each article when the source text has them. The bundled consolidated PDF has none, so its chunks carry the article number only.

## Key design decisions
| Decision | Why |
|---|---|
| Chunk by **article**, not fixed size | Articles are self-contained rules and the natural citation unit |
| **Hybrid** retrieval (BM25 + dense) | BM25 catches exact legal terms; embeddings catch dialect/paraphrase |
| **RRF** fusion | Uses ranks only, so no need to calibrate BM25 vs cosine scores |
| Arabic **normalization** + light stemming | Unifies أ/إ/آ, ة/ه, ى/ي, diacritics, Arabic-Indic digits |
| OpenAI-compatible client | Swap Groq ↔ Gemini ↔ OpenAI by editing `.env` only |
| PDF repair step | Fixes lam-alef ligatures and lines extracted in reversed word order (detected with in-document word-bigram statistics) |
| LLM **query rewriting** | Dialect question → formal legal Arabic, searched together with the original (multi-query RRF) |

## Evaluation
Retrieval is evaluated on 55 hand-labeled questions (`eval/questions.jsonl`): 35 in Modern Standard Arabic and 20 in Jordanian dialect, each mapped to the article(s) that answer it.

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25 (normalized Arabic) | 50.9% | 76.4% | 85.5% | 0.646 |
| Dense (multilingual-e5-small) | 69.1% | 90.9% | 90.9% | 0.791 |
| Hybrid, RRF equal weights | 63.6% | 89.1% | 92.7% | 0.760 |
| Hybrid, dense weight 1.5 | 69.1% | 90.9% | 92.7% | 0.792 |
| Hybrid, dense weight 2 | 72.7% | 90.9% | 92.7% | 0.817 |
| Hybrid, dense weight 3 | 70.9% | 90.9% | 92.7% | 0.807 |
| Hybrid w2 + LLM rewrite of **every** question | **74.5%** | 89.1% | 90.9% | 0.810 |
| **Hybrid w2 + LLM rewrite of dialect questions only (default)** | 72.7% | **94.5%** | **94.5%** | **0.827** |

By question style (default config):

| Style | n | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| MSA | 35 | 77.1% | 100.0% | 0.876 |
| Jordanian dialect | 20 | 65.0% | 85.0% | 0.742 |

Run `python -m eval.run_retrieval_eval --rewrite` to reproduce (rewrites are cached in `eval/rewrite_cache.json`).

**Findings**
1. **Keyword search breaks on dialect.** "بقدروا يجبروني أشتغل بمدينة ثانية" shares almost no words with Article 18 ("تغيير مكان اقامته"). BM25 MRR: 0.73 on MSA vs 0.49 on dialect.
2. **Embeddings fix most of it**: top-1 accuracy 51% → 69%.
3. **Naive fusion hurts.** Equal-weight RRF lowers top-1 because the weaker BM25 ranking drags good dense results down. Weighting dense 2× gives MRR 0.817.
4. **Rewriting every question is a wash** (MRR 0.817 → 0.810). The rewrites are good ("يفنشني" → "إنهاء خدمة العامل"), but rewriting MSA questions that were already fine only adds noise.
5. **Rewriting only dialect questions wins.** A small dialect-word detector (52/55 correct on the eval set) routes only informal questions to the LLM. Result: **MRR 0.827, Hit@5 94.5%**, and dialect Hit@5 80% → 85% with no loss on MSA. It also saves the extra LLM call for most MSA questions.

**Overall: BM25 → final system: Hit@5 85.5% → 94.5%, MRR 0.646 → 0.827.**

Remaining misses are all dialect: e.g. "خصم من راتبي" (Article 47) and "يجبروني أشتغل بمدينة ثانية" (Article 18). Next idea: a cross-encoder reranker, or a larger embedding model (multilingual-e5-base / bge-m3).

## Run it locally (Windows CMD)

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
Edit `.env` and put your Groq API key. Then put the law file (`.pdf` or `.txt`) in `data\raw\`.

```cmd
python -m scripts.build_index
python -m scripts.ask "كم مدة الإجازة السنوية؟"
python -m eval.run_retrieval_eval --questions eval\questions.jsonl
python app.py
```

### Tests

```cmd
python -m pytest -q
```

23 tests, no model download or API key needed:
- **Real law PDF:** all 142 articles are found once and in order, known article titles survive the PDF repair, every evaluation label points to a real article, and BM25 finds the right articles.
- **Arabic processing:** normalization, tokenization, article splitting, reversed-line repair.
- **Retrieval:** weighted RRF, the explicit-article boost, multi-query fusion, BM25 fallback when there are no embeddings.
- **Evaluation:** Hit@k and MRR on a hand-checked example.
- **Pipeline:** dialect-only rewriting, and a failed rewrite is logged while the question is still answered.

GitHub Actions runs `ruff check .` and the tests on every push and pull request.

### Optional: deploy to Hugging Face Spaces
```cmd
hf auth login
python -m scripts.deploy_space
```
Note: Gradio Spaces on Hugging Face now require a PRO subscription. The script stores the LLM key as a Space secret, never as a file.

## Project structure
```
rag/
  arabic.py     normalization + tokenization
  ingest.py     PDF/TXT -> article chunks
  index.py      BM25 + embeddings index
  retrieve.py   hybrid retriever (RRF, article boost, reranker)
  generate.py   grounded answer generation with citations
  pipeline.py   retrieve -> generate, with latency timing
scripts/        build_index, ask (CLI), deploy_space
eval/           retrieval evaluation (Hit@k, MRR)
tests/          pytest suite (no model or API key needed)
app.py          Gradio web demo
```

## Roadmap
- [x] Article-aware ingestion, hybrid retrieval, grounded generation, CLI, web demo
- [x] Retrieval evaluation harness
- [x] 55 labeled questions (MSA + dialect), retrieval results table
- [x] Weighted RRF tuning (dense weight 2)
- [x] Dialect query rewriting (LLM rewrites the question in MSA before retrieval)
- [x] Measure query rewriting impact → dialect-only rewriting (MRR 0.827)
- [ ] Answer evaluation: faithfulness & citation accuracy (LLM-as-judge)
- [ ] Reranker ablation
- [x] Demo recording in the README; one-command Hugging Face Spaces deploy script

## Data
The law text (`data/raw/jordan_labor_law.pdf`) is the public consolidated *Labour Law No. 8 of 1996 and its amendments*, as published by the Jordanian government. Check the official source for the latest amendments.

## Disclaimer
For educational purposes only. Not legal advice.
