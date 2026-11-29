"""Compare local model responses on fixed public example questions; review answers manually."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from cli import HOST, PDF, open_index
from rag import Chunk, add_continuations, ask_ollama, build_messages, check_citations, extract_chunks, goods_fault_context, hybrid_retrieve

QUESTIONS = [
    "My fridge is faulty. What can I ask the seller to do?",
    "If a fault is serious, can I reject goods and ask for a refund?",
    "A plumber has not finished my job within a reasonable time. What can I do?",
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', default=['llama3.2', 'qwen3.5:4b'])
    parser.add_argument('--output', default='model_comparison.json')
    args = parser.parse_args()
    store, chunks = open_index(), extract_chunks(PDF)
    results = []
    for question in QUESTIONS:
        docs = store.similarity_search(question, k=20)
        vectors = [Chunk(int(d.metadata['page']), d.page_content, d.metadata['section'], d.metadata['title'], d.metadata.get('subsection', '')) for d in docs]
        sources = goods_fault_context(question, hybrid_retrieve(question, chunks, vectors), chunks)
        for model in args.models:
            print(f'Testing {model}: {question}', flush=True)
            started = perf_counter()
            try:
                answer = ask_ollama(HOST, model, build_messages(question, [], sources))
                results.append({'model': model, 'question': question, 'seconds': round(perf_counter()-started, 1),
                                'sections': [x.section for x in sources], 'pages': [x.page for x in sources],
                                'citation_warnings': check_citations(answer, sources), 'answer': answer})
            except RuntimeError as exc:
                results.append({'model': model, 'question': question, 'seconds': round(perf_counter()-started, 1), 'error': str(exc)})
    Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved {args.output}. Citation checks do not assess answer accuracy; review answers manually.')

if __name__ == '__main__':
    main()
