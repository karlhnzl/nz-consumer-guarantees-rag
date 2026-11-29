"""Evaluate section retrieval; lexical mode works without Ollama or Chroma."""
import argparse
import json
from pathlib import Path
from rag import Chunk, extract_chunks, hybrid_retrieve
from cli import PDF, open_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical-only", action="store_true", help="Run without embeddings, for a baseline.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--dataset", default="evaluation.json")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    cases = json.loads((Path(__file__).parent / args.dataset).read_text(encoding="utf-8-sig"))
    chunks = extract_chunks(PDF)
    store = None if args.lexical_only else open_index()
    total_expected = total_found = 0
    for case in cases:
        vectors = []
        if store:
            docs = store.similarity_search(case["question"], k=20)
            vectors = [Chunk(int(d.metadata["page"]), d.page_content, d.metadata["section"], d.metadata["title"], d.metadata.get("subsection", "")) for d in docs]
        found = hybrid_retrieve(case["question"], chunks, vectors, limit=args.k)
        sections = {c.section for c in found}
        expected = set(case["expected_sections"])
        hits = sections & expected
        total_expected += len(expected)
        total_found += len(hits)
        print(f"{case['id']}: {len(hits)}/{len(expected)} expected sections; retrieved {', '.join(c.section for c in found)}")
    print(f"\nSection recall@{args.k}: {total_found}/{total_expected} = {total_found / total_expected:.1%}")
    print("Retrieval-only metric; it does not assess legal correctness or answer quality.")

if __name__ == "__main__":
    main()
