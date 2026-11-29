"""CLI backed by a persistent Chroma index and local Ollama models."""
import hashlib
import os
from pathlib import Path
import sys

from colorama import Fore, Style, just_fix_windows_console


from rag import (Chunk, SOURCE, as_is_context, as_is_overview, coverage_context,
                 coverage_overview, durability_overview, ask_ollama, build_messages,
                 check_citations, extract_chunks, format_reply, generate_cited_answer, goods_fault_context,
                 goods_fault_fallback, hybrid_retrieve, performance_claim_context,
                 performance_claim_overview, quality_context, retrieval_query,
                 service_fault_context, service_fault_overview, source_only_overview, validate_goods_answer)

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "data" / "consumer-guarantees-act-2026-01-24.pdf"
INDEX = os.environ.get("CHROMA_DIR", str(ROOT / ".chroma"))
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "mxbai-embed-large")
INDEX_VERSION = "subsections-clean-v5"
ORANGE = "\x1b[38;5;208m"


def collection_name(path, embedding_model):
    digest = hashlib.sha256(path.read_bytes() + embedding_model.encode() + INDEX_VERSION.encode()).hexdigest()[:20]
    return "cga_" + digest


def open_index(path=PDF, directory=INDEX, host=HOST, model=EMBED_MODEL):
    # Imports are kept here so the core can be tested without downloading packages.
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings

    class SearchEmbeddings(OllamaEmbeddings):
        def embed_query(self, text):
            if model.split(":")[0] == "mxbai-embed-large":
                text = "Represent this sentence for searching relevant passages: " + text
            return super().embed_query(text)

    embeddings = SearchEmbeddings(model=model, base_url=host)
    store = Chroma(collection_name=collection_name(path, model), persist_directory=directory,
                   embedding_function=embeddings, collection_metadata={"hnsw:space": "cosine"})
    chunks = extract_chunks(path)
    if store._collection.count() != len(chunks):
        print(f"Building local index for {len(chunks)} passages; this may take a few minutes...", flush=True)
        # Stable IDs let a later run safely resume an interrupted indexing operation.
        store.add_texts([c.text for c in chunks],
                        metadatas=[{"page": c.page, "section": c.section, "title": c.title, "subsection": c.subsection} for c in chunks],
                        ids=[f"page-{c.page}-chunk-{i}" for i, c in enumerate(chunks)])
    return store


def colour_text(text, colour, enabled):
    """Colour terminal output without adding escape codes to redirected output."""
    return f"{colour}{text}{Style.RESET_ALL}" if enabled else text


def read_question(colour_enabled):
    """Keep the input colour active while the terminal echoes typed characters."""
    if colour_enabled:
        print(Fore.LIGHTCYAN_EX, end="", flush=True)
    try:
        return input("\nYou: ").strip()
    finally:
        if colour_enabled:
            print(Style.RESET_ALL, end="", flush=True)


def main():
    # PDF text can contain Unicode characters absent from Windows legacy code pages.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    just_fix_windows_console()
    colour_enabled = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    print("NZ Consumer Guarantees Assistant | q to quit | sources to inspect passages")
    print(f"Source: {SOURCE}. General information only; check current law.")
    try:
        store = open_index()

    except Exception as exc:
        print(f"Could not prepare the index: {exc}\nCheck Ollama is running and both models are pulled.", file=sys.stderr)
        return 1
    chunks = extract_chunks(PDF)
    history = []
    last_sources = []
    disclaimer_shown = False
    while True:
        try:
            question = read_question(colour_enabled and sys.stdin.isatty())
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0
        if question.lower() in {"q", "quit"}:
            print("Goodbye.")
            return 0
        if not question:
            continue
        if question.lower() == "sources":
            if not last_sources:
                print(colour_text("No passages have been retrieved yet.", Fore.LIGHTYELLOW_EX, colour_enabled))
            for source in last_sources:
                label = f"[PDF page {source.page}] Act section {source.section}: {source.title}"
                print(colour_text(f"\n{label}\n{source.text}", Fore.LIGHTYELLOW_EX, colour_enabled))
            continue
        try:
            # Include the previous question for brief conversational follow-ups.
            prior = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
            query = retrieval_query(question, prior)
            docs = store.similarity_search(query, k=20)
            vector_chunks = [Chunk(int(d.metadata["page"]), d.page_content, d.metadata["section"], d.metadata["title"], d.metadata.get("subsection", "")) for d in docs]
            ranked = hybrid_retrieve(query, chunks, vector_chunks)
            ranked = quality_context(question, ranked, chunks)
            quality_selected = len(ranked) >= 2 and ranked[0].section == "6" and ranked[1].section == "7"
            sources = goods_fault_context(query, ranked, chunks)
            as_is_sources = as_is_context(question, chunks)
            performance_sources = performance_claim_context(question, chunks) if not as_is_sources else []
            coverage_sources = coverage_context(question, chunks) if not as_is_sources and not performance_sources else []
            service_sources = service_fault_context(question, chunks) if not coverage_sources else []
            if as_is_sources:
                sources = as_is_sources
            elif performance_sources:
                sources = performance_sources
            elif coverage_sources:
                sources = coverage_sources
            elif service_sources:
                sources = service_sources
            if not sources:
                print(colour_text("\nAssistant: " + format_reply("I couldn't find relevant passages. Please rephrase.", not disclaimer_shown), Fore.LIGHTYELLOW_EX, colour_enabled))
                disclaimer_shown = True
                continue
            notice = ""
            overview = goods_fault_fallback(sources)
            using_goods_path = bool(overview) and len(sources) >= 8 and sources[0].section == "6" and sources[1].section == "7"
            if as_is_sources:
                answer = as_is_overview(as_is_sources)
                warnings = check_citations(answer, sources)
            elif performance_sources:
                answer = performance_claim_overview(performance_sources)
                warnings = check_citations(answer, sources)
            elif coverage_sources:
                answer = coverage_overview(question, coverage_sources)
                warnings = check_citations(answer, sources)
            elif service_sources:
                answer = service_fault_overview(service_sources)
                warnings = check_citations(answer, sources)
            else:
                answer, warnings, _ = generate_cited_answer(
                    question, history if query != question else [], sources, HOST, MODEL,
                    validator=validate_goods_answer if using_goods_path else None)
                if answer is None:
                    replacement = overview if using_goods_path else (durability_overview(sources) if quality_selected else None)
                    answer = replacement or source_only_overview(sources)
                    notice = "A model answer could not be verified for citations; showing source-based information.\n\n"
                    # The fallback is generated from retrieved source metadata; the
                    # citation check still cannot validate the substance of claims.
                    warnings = check_citations(answer, sources)
            print(colour_text("\nAssistant: " + format_reply(notice + answer, not disclaimer_shown), Fore.LIGHTYELLOW_EX, colour_enabled))
            disclaimer_shown = True
            for warning in warnings:
                print("\nCITATION WARNING: " + warning)
            last_sources = sources
            print(colour_text("\nType 'sources' to inspect the retrieved passages. Check cited pages and current law.", ORANGE, colour_enabled))
            history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
        except Exception as exc:
            print(f"\nCould not answer: {exc}\nCheck Ollama is running and the models are available.", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
