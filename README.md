Smart Query Retrieval System - Phase 1

This repository contains Phase 1 of the Smart Query Retrieval System project.

The full project is being developed in three phases:

1. Phase 1 - Local retrieval prototype
   Build query preprocessing, TF-IDF ranking, cosine similarity scoring, and a CLI demo over sample documents.
2. Phase 2 - Web search integration
   Connect the system to a real search API such as Google Custom Search or Bing Search and collect live results.
3. Phase 3 - Final presentation layer
   Add a polished user-facing interface, cleaner result presentation, and project-level refinements for deployment or demonstration.

Phase 1 scope

- Query preprocessing with tokenization, stop-word removal, and normalization
- Local TF-IDF document representation
- Cosine-similarity ranking of documents
- CLI output with ranked titles, snippets, URLs, and scores
- Unit tests for the core retrieval logic

Project structure

- `retriever/core.py` - preprocessing, vector building, and ranking logic
- `retriever/cli.py` - command-line interface for Phase 1
- `data/sample_docs.json` - sample document collection for the local prototype
- `tests/test_core.py` - unit tests for Phase 1 verification

How to verify Phase 1

1. Make sure Python 3.8+ is installed.
2. Run the test suite:

```bash
python -m unittest discover -s tests -v
```

3. Run the CLI with a sample query:

```bash
python -m retriever.cli "smart query retrieval"
```

Expected result

- The tests should pass.
- The CLI should print ranked results with titles, snippets, URLs, and relevance scores.
- Documents related to retrieval systems or TF-IDF should appear near the top for matching queries.

Windows note

If `python` opens the Microsoft Store or fails because of App Execution Aliases, use your installed Python executable directly, for example:

```bash
C:\Users\<your-user>\AppData\Local\Programs\Python\Python312\python.exe -m unittest discover -s tests -v
```

Phase status

- Phase 1: Ready for verification
- Phase 2: Not started yet
- Phase 3: Not started yet
