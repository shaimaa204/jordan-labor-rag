"""Ask a question from the terminal.

Usage:
    python -m scripts.ask "كم مدة الإجازة السنوية؟"
    python -m scripts.ask "..." --retrieve-only     # show retrieved articles, no LLM call
"""
import argparse
import sys

from rag.config import settings


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic output on Windows CMD
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("-k", type=int, default=settings.top_k)
    ap.add_argument("--retrieve-only", action="store_true")
    args = ap.parse_args()

    if args.retrieve_only:
        from rag.retrieve import HybridRetriever

        r = HybridRetriever(settings.index_dir)
        for h in r.search(args.question, k=args.k, mode=args.mode):
            print(f"{h.score:.4f}  {h.chunk.label:<20} via {h.source}")
            print("   ", h.chunk.text[:150].replace("\n", " "), "...\n")
        return

    from rag.pipeline import RAGPipeline

    res = RAGPipeline().ask(args.question, k=args.k, mode=args.mode)
    if res.rewritten:
        print(f"[Rewritten query] {res.rewritten}\n")
    print(res.answer)
    print("\nSources:", ", ".join(h.chunk.label for h in res.hits))
    print(f"Rewrite: {res.rewrite_ms:.0f} ms | Retrieval: {res.retrieval_ms:.0f} ms | "
          f"Generation: {res.generation_ms:.0f} ms")


if __name__ == "__main__":
    main()
