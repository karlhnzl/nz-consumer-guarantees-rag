# Tests

Run the automated tests from the project folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use the installed Python dependencies and the included Act PDF. They do **not** need a running Ollama server: model calls are mocked where necessary.

| File | What it checks |
| --- | --- |
| `test_pdf_extraction.py` | Text cleanup, section boundaries and page continuations |
| `test_retrieval.py` | Keyword and hybrid search, section requests and cross-references |
| `test_response_routes.py` | Conditional responses for goods, services, coverage and “as is” questions |
| `test_performance_claim.py` | Battery-performance questions against the included Act PDF |
| `test_citations.py` | Citation validation, retry and source-only fallback |
| `test_model_client.py` | Prompt contents and Ollama connection errors |
| `test_colours.py` | Terminal colours and plain redirected output |

For a short set of interactive examples, see [MANUAL_TESTS.md](MANUAL_TESTS.md).

## Retrieval evaluation

The JSON files in the project root are a separate retrieval evaluation, not unit tests. Each entry contains an `id`, a `question` and `expected_sections`. Run the evaluation with Ollama running:

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --dataset evaluation_heldout.json
```

The reported recall indicates whether expected sections appeared in the search results. It does not assess answer quality or legal accuracy. Both datasets have been examined during development, so neither is a blind evaluation. See [EVALUATION.md](../EVALUATION.md) for details.
