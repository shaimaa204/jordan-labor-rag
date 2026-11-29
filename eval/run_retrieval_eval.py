"""Measure retrieval quality and compare BM25 vs dense vs hybrid.

Each line of the questions file:
    {"question": "...", "expected_articles": [29, 30]}

Metrics:
- Hit@k : % of questions where at least one correct article is in the top k
- MRR   : mean of 1/rank of the first correct article (1.0 = always first)

Usage:
    python -m eval.run_retrieval_eval --questions eval/questions.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

from rag.config import settings
from rag.retrieve import HybridRetriever

KS = (1, 3, 5)


def evaluate(retriever: HybridRetriever, questions: list[dict], mode: str,
             dense_weight: float = 1.0, rewrites: dict[str, str] | None = None,
             rewrite_weight: float = 1.0) -> dict:
    hits_at = {k: 0 for k in KS}
    rr_sum = 0.0
    failures = []
    for q in questions:
        expected = set(q["expected_articles"])
        extra = [rewrites[q["question"]]] if rewrites else None
        if rewrite_weight == float("inf"):  # rewritten question only
            results = retriever.search(rewrites[q["question"]], k=max(KS), mode=mode,
                                       dense_weight=dense_weight)
        else:
            results = retriever.search(q["question"], k=max(KS), mode=mode, dense_weight=dense_weight,
                                       extra_queries=extra, extra_weight=rewrite_weight)
        ranks = [i for i, h in enumerate(results, start=1) if h.chunk.article in expected]
        first = ranks[0] if ranks else None
        for k in KS:
            hits_at[k] += int(first is not None and first <= k)
        rr_sum += 1 / first if first else 0
        if first is None:
            failures.append((q["question"], sorted(expected), [h.chunk.article for h in results]))
    n = len(questions)
    return {
        **{f"hit@{k}": hits_at[k] / n for k in KS},
        "mrr": rr_sum / n,
        "failures": failures,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--out", default="eval/results.json")
    ap.add_argument("--rewrite", action="store_true",
                    help="also test LLM query rewriting (needs LLM_API_KEY; cached in eval/rewrite_cache.json)")
    args = ap.parse_args()

    questions = [json.loads(line) for line in Path(args.questions).read_text(encoding="utf-8").splitlines() if line.strip()]
    retriever = HybridRetriever(settings.index_dir, rrf_k=settings.rrf_k)
    rewrites = None
    if args.rewrite:
        from rag.generate import Generator
        from rag.rewrite import QueryRewriter

        gen = Generator(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
        rw = QueryRewriter(gen.complete, Path("eval/rewrite_cache.json"))
        rewrites = {}
        for i, q in enumerate(questions, 1):
            rewrites[q["question"]] = rw.rewrite(q["question"])
            print(f"\rRewriting questions {i}/{len(questions)}", end="", flush=True)
        print("\n")

    # (label, mode, dense_weight, rewrites). Hybrid is tried with several fusion weights.
    # (label, mode, dense_weight, rewrites, rewrite_weight)
    runs = [("bm25", "bm25", 1.0, None, 1.0)]
    if retriever.has_dense:
        runs += [("dense", "dense", 1.0, None, 1.0)]
        runs += [(f"hybrid_w{w:g}", "hybrid", w, None, 1.0) for w in (1, 1.5, 2, 3)]
    if rewrites:
        from rag.arabic import looks_dialect

        # Same rewrites, but applied only to questions that look like dialect
        dialect_rw = {q: (rq if looks_dialect(q) else q) for q, rq in rewrites.items()}
        runs += [("bm25+rw_all", "bm25", 1.0, rewrites, 1.0),
                 ("bm25+rw_dialect", "bm25", 1.0, dialect_rw, 1.0)]
        if retriever.has_dense:
            runs += [("hybrid_w2+rw_all", "hybrid", 2.0, rewrites, 1.0),
                     ("hybrid_w2+rw_dial", "hybrid", 2.0, dialect_rw, 1.0)]

    print(f"{len(questions)} questions\n")
    print(f"{'run':<18} " + " ".join(f"{'hit@'+str(k):>7}" for k in KS) + f" {'MRR':>7}")
    all_results = {}
    for label, mode, w, rws, rww in runs:
        r = evaluate(retriever, questions, mode, w, rws, rww)
        all_results[label] = r
        print(f"{label:<18} " + " ".join(f"{r[f'hit@{k}']:>7.1%}" for k in KS) + f" {r['mrr']:>7.3f}")

    # Per-style breakdown (MSA vs dialect) for the best run
    styles = sorted({q.get("style") for q in questions if q.get("style")})
    if styles:
        best_label = max(all_results, key=lambda m: all_results[m]["mrr"])
        best_mode, best_w, best_rw, best_rww = next(
            (m, w, rw, rww) for lbl, m, w, rw, rww in runs if lbl == best_label)
        print(f"\nBy question style ({best_label}):")
        for s in styles:
            sub = [q for q in questions if q.get("style") == s]
            r = evaluate(retriever, sub, best_mode, best_w, best_rw, best_rww)
            print(f"  {s:<8} n={len(sub):<3} hit@1={r['hit@1']:.1%}  hit@5={r['hit@5']:.1%}  MRR={r['mrr']:.3f}")

    best = max(all_results, key=lambda m: all_results[m]["mrr"])
    if all_results[best]["failures"]:
        print(f"\nMisses for '{best}' (question | expected | got):")
        for q, exp, got in all_results[best]["failures"]:
            print(f"  - {q} | {exp} | {got}")

    Path(args.out).write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
