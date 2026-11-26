"""Step 1: read the law from data/raw/, split into articles, build the index.

Usage:
    python -m scripts.build_index              # BM25 + embeddings
    python -m scripts.build_index --no-dense   # BM25 only (fast, no model download)
"""
import argparse
from collections import Counter

from rag.config import settings
from rag.index import build_index
from rag.ingest import load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-dense", action="store_true", help="skip embeddings")
    args = ap.parse_args()

    chunks = load_corpus(settings.raw_dir, settings.max_chunk_chars, settings.chunk_overlap_chars)
    articles = sorted({c.article for c in chunks if c.article is not None})
    print(f"Chunks: {len(chunks)} | Articles found: {len(articles)} "
          f"(from {articles[0]} to {articles[-1]})")

    # Sanity checks: gaps usually mean the PDF text was extracted badly
    missing = sorted(set(range(articles[0], articles[-1] + 1)) - set(articles))
    if missing:
        print(f"WARNING: missing article numbers: {missing[:30]}")
    dupes = [n for n, cnt in Counter(c.article for c in chunks if c.part == 1).items() if cnt > 1]
    if dupes:
        print(f"Note: repeated article numbers (amended/repealed?): {dupes[:30]}")

    print("\nSample chunk (check that the Arabic reads correctly):")
    print("-" * 60)
    sample = next(c for c in chunks if c.article is not None)
    print(sample.label, "|", sample.chapter)
    print(sample.text[:400])
    print("-" * 60)

    model = None if args.no_dense else settings.embedding_model
    if model:
        print(f"\nEmbedding with {model} (first run downloads the model)...")
    build_index(chunks, settings.index_dir, model)
    print(f"Index saved to {settings.index_dir}")


if __name__ == "__main__":
    main()
