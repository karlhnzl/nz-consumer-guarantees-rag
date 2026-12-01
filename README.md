# NZ Consumer Guarantees RAG (Ollama + LangChain + Chroma)

## Why I built this

I’m passionate about the Consumer Guarantees Act (CGA) and the protection it gives consumers in New Zealand. The Act helped me personally: after a single hearing, I was able to obtain a refund for a laptop that cost more than $2,000. That experience showed me how valuable it can be to understand your consumer rights and know where to find the relevant law.

Finding and understanding legislation can be difficult, especially without a legal background. Before tools like this, working through the Act and identifying relevant sections could take considerable time. I built this project both to learn about retrieval-augmented generation (RAG) agents and to explore how a local AI tool might help people find useful starting points when preparing their own questions, notes or hearing script.

The assistant is a learning aid, not a lawyer. Its answers can be incomplete or wrong, so the legislation and your own evidence should remain the primary sources when preparing a claim.

A local Python assistant for basic questions about New Zealand’s **Consumer Guarantees Act 1993**. It searches the included Act and returns source-page references in a terminal chat.

- **Chat model:** `qwen3.5:4b` via Ollama
- **Embeddings:** `mxbai-embed-large` via Ollama
- **Search:** BM25 keyword and Chroma vector search
- **Vector store:** Chroma via LangChain, persisted locally
- **Interface:** CLI; type `sources` to inspect passages and `q` to quit

> **General information, not legal advice.** The bundled Act is a snapshot as at **24 January 2026**. Cross-reference answers with the [current Consumer Guarantees Act 1993](https://www.legislation.govt.nz/act/public/1993/91/en/latest/) as the primary source. The app can miss material or produce incorrect answers and citations.

## Quickstart

Install Python 3.10–3.13 and [Ollama](https://ollama.com/). Start Ollama, then run these commands in PowerShell from the project folder:

```powershell
ollama pull qwen3.5:4b
ollama pull mxbai-embed-large
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe cli.py
```

The first run extracts the included Act PDF and builds the local `.chroma` index. Later runs reuse it. Initial downloads require internet access; the default setup runs locally afterwards. Type a question and press Enter, use `sources` to inspect retrieved passages, and `q` to quit. Prompts and typed input appear in bright cyan; assistant replies and source passages appear in soft yellow, and the source reminder appears orange on terminals that support it. Set `NO_COLOR` to disable colour.

## Example questions

- “Is a phone I bought from a business covered by the CGA?”
- “A household appliance has a recurring fault. What sections might be relevant?”
- “A product’s battery life is much shorter than advertised. Which sections should I check?”
- “What can I do about faulty fence work?”

### Example session

An electric-bike question and the assistant's response:

![CLI showing an electric-bike question and the assistant's response with citations](docs/images/electric-bike-answer.png)

Entering `sources` displays the retrieved passages from the Act:

![CLI showing passages retrieved by the sources command](docs/images/electric-bike-sources.png)

The following is an excerpt from a local run using an electric-bike question. The `sources` command returned additional passages beyond the one shown here.

```text
You: I have an electric bike I bought about 2 years ago for $1500. The battery
now lasts only 20 minutes, although it was advertised as lasting 6 hours.
What sections can I use in my tribunal hearing?

Assistant: The following sections may be relevant to your hearing; which ones
apply depends on the purchase, the statement made and the evidence of the fault:

* Sections 6–7: acceptable quality, including reasonable durability and
  relevant representations [PDF page 11].
* Section 9: whether goods supplied by description correspond with that
  description [PDF page 14]. Section 8: fitness for a particular purpose made
  known to or represented by the supplier, subject to the Act's reliance
  conditions [PDF page 14].
* Sections 13–14: a manufacturer's express guarantee may be relevant if the
  statement qualifies and is binding under section 14. Who made the statement
  and how it was given matter; an advertisement is not automatically such a
  guarantee [PDF page 15] [PDF page 16].
* Sections 18, 20–21 and 23: possible supplier remedies and the conditions for
  rejecting goods. A refund or replacement is not automatic [PDF page 17]
  [PDF page 18] [PDF page 19] [PDF page 20].

Keep the original advertisement or sales statement, any stated test conditions,
purchase and repair records, and evidence of battery performance and usage.

You: sources

[PDF page 11] Act section 6: Guarantee as to acceptable quality
(1) Subject to section 41, where goods are supplied to a consumer there is a
guarantee that the goods are of acceptable quality.
```

The first response also displays a link to the current Act and a general-information disclaimer. Answers can vary, and citations should be checked against the source.

## How it works

```mermaid
flowchart TD
    subgraph Startup
        direction LR
        A[Act PDF] --> P[Extract and chunk passages]
        P --> I[Open or build Chroma index]
    end

    subgraph Each_question[Each question]
        direction LR
        Q[User question] --> S[Hybrid keyword and vector search]
        S --> R[Select relevant passages]
        R --> M[Generate answer or select template]
        M --> C[Check citations]
        C --> U[Display response and page references]
    end
    Startup --> Each_question
```

The app extracts sections and subsections from the PDF, creates embeddings with Ollama and stores them in Chroma. It combines keyword and vector ranking, with targeted source selection and conditional templates for some common questions. Other questions are answered by the local model using retrieved text. The first reply includes a link to the legislation.

`[PDF page N]` refers to a physical page of the bundled PDF. Citation checks flag missing or unretrieved pages and, when a section and citation occur in the same sentence, check that a cited page contains a retrieved passage for that section. The model gets one retry if its citations fail; if that still fails, the CLI displays source-based information or a list of retrieved sections rather than an uncited draft. These checks **do not establish that a passage supports a claim or that an answer is correct**.

## Project layout

```text
.
├── cli.py                   # Terminal interface and local index
├── rag.py                   # Extraction, retrieval and response helpers
├── app.py                   # Earlier optional Streamlit prototype
├── data/
│   └── consumer-guarantees-act-2026-01-24.pdf
├── evaluate.py              # Retrieval evaluation
├── evaluation.json          # Development questions
├── evaluation_heldout.json  # Comparison questions, inspected during development
├── compare_models.py        # Small local model comparison
├── tests/
└── requirements.txt
```

The optional Streamlit prototype can be started with `streamlit run app.py` in an activated environment. It binds to `127.0.0.1` by default, uses keyword search and does not have all CLI features.

## Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_MODEL` | `qwen3.5:4b` | Chat model |
| `EMBED_MODEL` | `mxbai-embed-large` | Embedding model |
| `CHROMA_DIR` | `.chroma` in the project folder | Persistent index location |

For example, install and select another model in PowerShell:

```powershell
ollama pull llama3.2
$env:OLLAMA_MODEL = "llama3.2"
.\.venv\Scripts\python.exe cli.py
```

The local default keeps questions and retrieved text on your machine. If you configure a remote Ollama endpoint, that endpoint receives your question, relevant conversation and retrieved passages. Changing the PDF, embedding model name or index version creates a separate collection. The extractor is tailored to the included PDF edition.

## Tests and evaluation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --dataset evaluation_heldout.json
```

Ollama must be running for vector evaluation. Add `--lexical-only` for keyword-only evaluation or `--k` to change the result cutoff. The section-recall metric measures retrieval, not legal accuracy. The datasets were inspected during development and are not blind tests; see [EVALUATION.md](EVALUATION.md). For a guide to the individual automated test files, see [tests/README.md](tests/README.md).

## Future improvements

Ideas for future development include:

- Expand the evaluation set with more realistic consumer questions across faulty goods, services, delivery, warranties and remedies, including questions with missing or ambiguous facts.
- Develop an independent set of test cases and review both retrieval and answer quality against the Act, including whether citations support the claims made.
- Explore adding relevant, publicly available Disputes Tribunal decisions as a separate source of examples of how the Act has been applied. Clearly identify each decision and distinguish its facts and outcome from the legislation.
- Improve retrieval and citations across multiple sources, so answers identify whether a passage comes from the Act or a decision and link back to the original document.
- Investigate ways to keep the legislation snapshot up to date and compare further local models for accuracy, response time and hardware requirements.

These are potential additions, not current features. The app currently retrieves from the bundled Act only; adding examples to the evaluation set would test the app rather than train its model.

## Troubleshooting

- **Ollama unavailable:** Start Ollama and check `OLLAMA_HOST`.
- **Model not found:** Pull both models listed in Quickstart, or the models named in your environment variables.
- **First run is slow:** PDF extraction and embedding happen before the first search.
- **Citation warning:** Type `sources` and check the original Act. Even a citation that passes validation can be wrong or incomplete.
- **Unexpected results:** Rephrase the question or specify an Act section, then check the underlying text.

## Limitations

This is a small local research tool, not legal advice or a complete legal database. The snapshot can become outdated, PDF extraction can contain errors, and the model or templates can omit important qualifications. Check current law and seek appropriate advice before relying on an answer.

## Licence and legislation source

The project code is available under the [MIT License](LICENSE). Third-party dependencies and models have their own licences.

The bundled Consumer Guarantees Act 1993 PDF is a separate legislative source, not project-authored code. It is a snapshot as at 24 January 2026 from [New Zealand Legislation](https://www.legislation.govt.nz/act/public/1993/91/en/latest/); consult that site for the current Act.
