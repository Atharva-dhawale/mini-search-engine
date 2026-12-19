# MiniSearch — A Lightweight Information Retrieval Engine

MiniSearch is a small, from-scratch search engine: upload text/Markdown/PDF documents
and query them with natural-language search, ranked by relevance using hand-implemented
TF-IDF and BM25 — not a full-text-search library, and not string matching.

This project has been through a full audit pass (see `AUDIT.md`) that found and fixed
several real correctness and efficiency bugs, including a genuinely incorrect cosine
similarity formula. This README describes the system **as it exists after those fixes**.

## Features

- Document ingestion (`.txt`, `.md`, `.pdf`) with clean error handling for malformed files
- Hand-written preprocessing pipeline: lowercase → tokenize → stopword removal → Porter stemming
- A real inverted index (postings + a forward index), persisted to SQLite
- TF-IDF ranking with **standard, full-document-vector cosine similarity**
- BM25 ranking with configurable `k1`/`b`
- Search snippets that highlight the most relevant region of a document (XSS-safe)
- Evaluation harness: Precision@K, Recall@K, F1@K, MRR against a hand-labeled query set
- Benchmark script measuring real indexing time and search latency at increasing corpus sizes
- A React + TypeScript UI (search, documents, stats)

## 1. Architecture

```mermaid
flowchart TD
    Browser[Browser]
    UI[React and TypeScript UI<br/>Vite in development, Nginx in Docker]
    API[FastAPI routes]
    Ingest[Document ingestion<br/>TXT, Markdown, PDF]
    Engine[SearchEngine]
    Index[In-memory inverted and forward indexes]
    Rank[Candidate retrieval and TF-IDF or BM25 ranking]
    SQLite[(SQLite<br/>documents, terms, postings, metadata)]
    Snippet[Snippet generation and highlighting]

    Browser --> UI
    UI -->|/api requests| API
    API --> Ingest
    Ingest --> Engine
    Engine --> Index
    Engine --> SQLite
    SQLite -->|index loaded at startup| Index
    Index --> Rank
    Rank --> Snippet
    Snippet --> API
    API --> Browser
```

```text
Document -> Text Extraction -> Tokenization -> Normalization -> Stopword Removal
    -> Stemming -> Inverted Index -> Candidate Retrieval -> Term Statistics
    -> TF-IDF / BM25 -> Ranking -> Top-K -> Snippet Generation
```

Document storage, index storage, search logic, the API, and the frontend are separate
modules (`app/documents`, `app/database`, `app/search`, `app/api`, `frontend/src`).

## Application screenshot

The screenshot below was captured from the Docker Compose app after uploading the
included virtual-memory sample document and searching for `virtual memory`.

![MiniSearch search results for virtual memory](docs/screenshots/search-results.png)

## 2. How the inverted index works

A naive engine scans every document on every query — O(N × |doc|). MiniSearch instead
builds an **inverted index**: a mapping from each term to the documents that contain it
(a *posting list*), with term frequency:

```text
"database":
    doc1 -> TF 4
    doc3 -> TF 2
    doc7 -> TF 6
```

This is the literal structure `app/search/index.py` builds, verified by
`test_posting_list_term_frequencies_correct` against a real three-document corpus. A
query only ever touches documents that share at least one term with it.

**Complexity, precisely** (an earlier version of this README overstated this — see
`AUDIT.md`): an in-memory dict lookup for a term is average-case O(1). The equivalent
lookup against the persisted SQLite `postings` table, which has a B-tree index on
`term`, is O(log P) where P is the total number of posting rows — not O(1). Either way,
search cost is proportional to the size of the candidate set (documents sharing a term
with the query), not the size of the corpus — that's the actual payoff of an inverted
index, and it doesn't require an inaccurate complexity claim to be true.

MiniSearch also maintains a small **forward index** (`doc_terms: doc_id -> {term: tf}`),
the mirror image of the postings map. This exists for two reasons, both found during
audit: (1) computing a document's true TF-IDF vector norm needs every term in that
document, not just the query's terms — see section 3; (2) deleting a document used to
require scanning every posting list in the whole index (O(vocabulary size)) to find
which ones contained it; with the forward index, deletion is O(that document's own
terms) instead.

The index is built at upload time, kept in memory for fast queries, and persisted
**incrementally** to SQLite — adding or removing one document only writes the rows for
that document's own terms, not the whole postings table. A full re-tokenization only
happens via the explicit `POST /api/index/rebuild` endpoint.

## 3. How TF-IDF works

**Term frequency:** `TF(t, d) = count of t in d`.

**Inverse document frequency**, smoothed so it's never zero or undefined:

```
IDF(t) = log( (1 + N) / (1 + df(t)) ) + 1
```

```
TF-IDF(t, d) = TF(t, d) x IDF(t)
```

**Cosine similarity** between the query and document TF-IDF vectors:

```
cos(q, d) = (q . d) / (||q|| x ||d||)
```

**This is the one place the audit found a real mathematical bug, and it's worth being
explicit about.** An earlier version computed `||d||` (the document's vector norm) using
*only the terms the query happened to mention* — not the document's full term vector.
That is not standard cosine similarity: it silently discards every dimension the query
doesn't touch. Concretely, a document containing *only* the query's terms, in exactly
the query's proportions, would score a perfect `1.0` regardless of how much other,
irrelevant content the real document also contained — because the old code never looked
at that content.

The fix (`app/search/tfidf.py::document_vector_norm`) uses the forward index to compute
`||d||` over every term in the document, and is verified against a fully hand-calculated
3-document corpus (`test_matches_hand_calculated_cosine_similarity`):

```text
doc1: "the cat sat on the mat"   -> {cat, sat, mat}
doc2: "the dog sat on the log"   -> {dog, sat, log}
doc3: "cats and dogs are pets"   -> {cats, dogs, pets}   (no overlap with the query)
query: "cat sat"
```

N=3. `idf(sat) = ln(4/3)+1 ≈ 1.2877` (df=2), `idf(cat) = idf(mat) = ln(4/2)+1 ≈ 1.6931` (df=1).

- **doc1's correct score: 0.7824081412456458** (matches the test's hand calculation to
  the last decimal). It's *not* 1.0, because 1/3 of doc1's real content ("mat") is
  irrelevant to the query — exactly the property the old, buggy norm couldn't see.
- **doc2's correct score: 0.2867109723804671** — only "sat" overlaps.
- **doc3 never appears at all** — zero shared terms means it's not even a scoring
  candidate, which is the inverted index doing its job.

The dot product `q . d` was always computed correctly (summing only over query terms is
mathematically exact for a dot product — a document's weight on a term the query doesn't
mention contributes exactly zero regardless). Only the norm was wrong, and only the norm
needed fixing.

## 4. How BM25 works

```
                    TF(t,d) x (k1 + 1)
BM25(q,d) = sum IDF(t) x -----------------------------------------
                    TF(t,d) + k1 x (1 - b + b x |d|/avgdl)
```

with `IDF(t) = log( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )`.

**Term frequency saturation:** as `TF(t,d) -> infinity`, the fraction approaches a hard
ceiling of `k1 + 1`, so repeating a term doesn't linearly inflate the score the way raw
TF-IDF would. Measured directly: growing a term's frequency 100x (5 -> 500 occurrences)
moves the BM25 score by only ~1.08x (`test_term_frequency_saturation`).

**Document length normalization:** the `|d| / avgdl` term penalizes documents longer
than the corpus average. Measured directly: two documents with *identical* raw term
frequency for a query term, one padded with 100 extra filler words, score measurably
differently — the shorter one wins (`test_length_normalization_favors_shorter_relevant_doc`).

**`k1` and `b` are configurable** (an explicit audit requirement) — pass `bm25_k1`
and/or `bm25_b` in a `POST /api/search` request to override the defaults (`k1=1.5`,
`b=0.75`) for experimentation. `test_k1_and_b_are_configurable` verifies that `b=0`
(length normalization off) measurably changes a long document's relative ranking vs. the
default.

We do not claim BM25 is "better" than TF-IDF based on this project's tiny 12-document
evaluation corpus — see section 6.

## 5. Query pipeline

```text
Raw query -> lowercase -> tokenize -> stop-word removal -> stem
    -> query term-frequency vector -> candidate retrieval (union of posting lists)
    -> TF-IDF or BM25 scoring -> sort by score -> paginate -> Top-K
```

The exact same pipeline (`app/search/tokenizer.py`) runs on both documents at index time
and queries at search time. Verified edge cases: empty query, whitespace/punctuation-only
query, stopword-only query, unknown terms, repeated terms, mixed case — all return
well-defined (usually empty) results rather than crashing (`test_engine.py`,
`test_tfidf.py`, `test_bm25.py`).

**Scope note, stated plainly rather than left implicit:** the tokenizer's word-matching
regex is ASCII-only (`[A-Za-z0-9]+`, not a Unicode-aware pattern) — an earlier version of
this file's comment incorrectly called it "unicode-aware" and set `re.UNICODE`, a flag
that does nothing on an explicit character class. This has been corrected in both the
code comment and here: non-Latin-script documents are out of scope, consistent with the
English-only stopword list and stemmer (see Limitations).

## 6. Evaluation methodology

`evaluation/evaluate.py` loads the 12-document `sample_documents/` corpus and runs 15
hand-labeled queries from `evaluation/dataset/queries.json` against both rankers,
computing:

- **Precision@K** = (relevant docs in top K) / **K** — divided by K itself, not by
  however many results the engine actually returned. An earlier version divided by the
  latter, which silently inflates precision whenever a query returns fewer than K
  candidates (verified as a fixed regression in `evaluation/test_evaluate.py`).
- **Recall@K** = (relevant docs in top K) / (total relevant docs that exist)
- **F1@K** = harmonic mean of the two
- **MRR** = mean, across queries, of `1 / rank of the first relevant result`

Run it: `python evaluation/evaluate.py --k 5`. It uses a temporary SQLite file and never
touches your real `backend/data/minisearch.db`.

**Actual measured results** (K=5, 12-document corpus, 15 queries — small corpus,
illustrative rather than statistically strong):

| Metric | TF-IDF | BM25 |
|---|---|---|
| Mean Precision@5 | 0.307 | 0.307 |
| Mean Recall@5 | 0.967 | 0.967 |
| Mean F1@5 | 0.457 | 0.457 |
| MRR | 1.000 | 1.000 |

With only 12 documents, K=5, and typically 1–2 relevant documents per query, precision
is structurally capped low (a query with 2 relevant docs can score at most 2/5 = 0.4)
even for a system finding every relevant document — which recall confirms is happening
(0.967 mean). TF-IDF and BM25 land on identical aggregate numbers here: the corpus is
too small for their scoring differences (BM25's saturation and length normalization) to
change *which* documents land in the top 5, only their relative order within it. This is
a properly modest, honest read of a deliberately small evaluation set — not a claim that
BM25 is unambiguously better, which section 4 already declines to make.

## 7. Benchmark results

`evaluation/benchmark.py` generates **synthetic** documents (clearly labeled —
`synthetic-0001-systems.txt` etc.) at 50, 100, and 500 documents and measures real
indexing time and search latency. Run it: `python evaluation/benchmark.py`.

**Actual measured results:**

| Documents | Index Time | Avg Search Latency | Vocabulary |
|---|---|---|---|
| 50 | 0.3281s | 0.197ms | 113 terms |
| 100 | 0.5526s | 0.358ms | 163 terms |
| 500 | 3.3935s | 1.711ms | 563 terms |

**What "search latency" measures, precisely** (an explicit audit requirement — "make
sure search latency measures the search operation itself rather than unrelated database
writes, logging, or benchmark bookkeeping"): `search_time_ms` covers query preprocessing,
candidate retrieval, and ranking (`app/search/engine.py::search`, timed under the
engine's lock). It does **not** include the subsequent SQL fetch of title/snippet text
for the result page, snippet generation, or the separate SQLite write that records the
latency for `/api/stats` — those happen after the timer stops. An earlier version of this
benchmark included all of that in the reported number, which meant "search latency" was
dominated by SQLite connection overhead and snippet-regex work rather than by the actual
retrieval/ranking algorithm being benchmarked — the thing the benchmark exists to
measure. In the 2026-12-19 run above, average measured search latency was 0.197ms at 50
documents and 1.711ms at 500 documents. Full HTTP response time will be higher because
fetching result text and generating snippets happen outside this timer. These timings are
specific to this run and machine; they are not performance guarantees.

## 8. Design decisions

- **Inverted index instead of scanning documents** — the entire point of the project.
- **SQLite** — targets the realistic scale of a personal/portfolio document collection
  (hundreds to low-thousands of documents), where SQLite's zero operational overhead is
  the right tradeoff. See Limitations for where this stops being true.
- **TF-IDF and BM25 together, selectable at query time** — makes their differences
  (section 4) concrete and testable rather than asserted.
- **A single `threading.Lock` around index mutations** (added during audit — see
  `AUDIT.md`): FastAPI runs sync route handlers in a thread pool, so concurrent uploads
  are real, and the in-memory index's multi-step mutations aren't atomic under
  interleaving. A single coarse lock is easy to reason about and, at this project's
  scale, costs nothing measurable; finer-grained locking would be exactly the kind of
  complexity this project is trying to avoid.
- **FastAPI** — async-native, automatic OpenAPI docs at `/docs`, Pydantic validation.
- **React + Vite** — fast iteration, small enough surface (3 pages) not to distract from
  the IR core.
- **Duplicate uploads are allowed and indexed independently** — uploading the same file
  content twice creates two separate documents with separate IDs, rather than being
  deduplicated by content hash. This is a deliberate simplicity choice (content-hash
  deduplication is straightforward to add but wasn't judged worth the complexity for a
  portfolio-scale project) rather than an oversight; `test_duplicate_documents_both_indexed`
  documents and locks in this behavior.
- **No content-type/magic-byte validation beyond file extension** — a `.pdf` upload is
  parsed by pypdf, and any parse failure (including a non-PDF file renamed to `.pdf`) is
  caught and rejected cleanly (see section 9) rather than crashing. This gives most of
  the practical safety benefit of magic-byte sniffing without a separate validation pass.

## 9. Security

- **No arbitrary file writes**: uploaded content is never written to disk under a
  user-supplied path — it's extracted to a Python string and stored as a SQLite text
  column. There is no filesystem path built from a filename anywhere in the upload path,
  which is the strongest available defense against path traversal (stronger than
  filename sanitization alone, though `sanitize_filename` is also applied for the
  filename that gets *displayed* and stored as metadata).
- **XSS**: search snippets HTML-escape all document content before inserting highlighting
  `<mark>` tags — verified with a literal `<script>alert(1)</script>` in document text
  (`test_snippet_escapes_html_to_prevent_xss`); the frontend's `dangerouslySetInnerHTML`
  is safe specifically because the server never emits anything but escaped content plus
  its own `<mark>` tags.
- **Malformed/corrupt file uploads no longer crash the server** — a real bug found in
  audit: a corrupted, truncated, or non-PDF-renamed-to-`.pdf` upload used to raise an
  unhandled exception from deep inside `pypdf`. Fixed with a `CorruptFile` exception
  mapped to a clean HTTP 422, verified against garbage bytes, empty bytes, and a
  truncated PDF header (`test_ingestion.py`).
- **Unhandled-exception backstop**: a global FastAPI exception handler
  (`app/main.py::unhandled_exception_handler`) catches anything that escapes route logic
  and returns a generic `{"detail": "Internal server error"}` rather than any traceback
  detail, logging the real exception server-side only.
- **Upload size limit** (20MB) and **extension whitelist** (`.txt`, `.md`, `.pdf`) enforced.
- **CORS** is scoped to the local dev origins (`localhost:5173`); in the Docker setup the
  browser only ever talks to the nginx-served frontend origin, which proxies `/api`
  server-side, so CORS is not actually load-bearing there — it exists as a fallback for
  hitting the backend directly.
- **No authentication** — deliberately out of scope for a local portfolio project, not
  an oversight.

## 10. Limitations

- **No distributed indexing** — one machine, one SQLite file.
- **English-only** — ASCII tokenizer, English stopword list, and a Porter stemmer that
  covers the common suffix-stripping rules but isn't a byte-exact reproduction of every
  edge case in the 1980 paper.
- **No semantic search / embeddings** — purely lexical; "car" won't match "automobile."
  Deliberate scope boundary, not an oversight.
- **No typo tolerance / fuzzy matching.**
- **No content deduplication** — see section 8.
- **Small-scale corpus assumption** — the full index lives in RAM; fine for thousands of
  documents, not web-scale corpora.
- **A single coarse lock serializes all index mutations** — correct and simple, but would
  become a throughput bottleneck under genuinely high concurrent write load (well beyond
  what this project targets).

## 11. Future work

- Distributed indexing / sharding for larger corpora
- Semantic search via embeddings, and hybrid lexical+semantic retrieval
- Spelling correction and query expansion
- Result caching for repeated queries
- Content-hash-based duplicate detection
- Phrase queries using the position data already stored in `postings.positions` (captured
  but not yet used for phrase matching)

## Project structure

```text
minisearch/
├── backend/
│   ├── app/
│   │   ├── main.py               FastAPI app entrypoint + global exception handler
│   │   ├── dependencies.py       Shared SearchEngine singleton
│   │   ├── api/                  documents.py, search.py, stats.py routes
│   │   ├── database/             db.py, schema.sql
│   │   ├── documents/            ingestion.py (txt/md/pdf extraction)
│   │   ├── search/
│   │   │   ├── tokenizer.py      preprocessing pipeline + Porter stemmer
│   │   │   ├── index.py          inverted index + forward index, persist + load
│   │   │   ├── tfidf.py          TF-IDF + standard full-document cosine similarity
│   │   │   ├── bm25.py           BM25 with configurable k1/b
│   │   │   ├── ranker.py         dispatches tfidf/bm25, matched-terms
│   │   │   ├── snippet.py        relevant-region snippet + highlighting
│   │   │   └── engine.py         SearchEngine: DB + index + ranking + locking
│   │   └── models/schemas.py     Pydantic request/response models
│   ├── tests/                    pytest suite (76 tests)
│   ├── requirements.txt          Python version constraints
│   ├── requirements.lock.txt     exact dependency versions used by CI/Docker
│   ├── Dockerfile
│   └── .dockerignore
├── frontend/                     React + Vite + TypeScript
│   ├── package-lock.json         exact frontend dependency tree
│   ├── Dockerfile
│   └── .dockerignore
├── evaluation/
│   ├── dataset/queries.json      15 hand-labeled evaluation queries
│   ├── evaluate.py                Precision/Recall/F1/MRR for TF-IDF vs BM25
│   ├── test_evaluate.py           Unit tests for the metrics themselves (12 tests)
│   └── benchmark.py               Indexing time + search latency at 50/100/500 docs
├── sample_documents/              12-document corpus used by evaluate.py
├── docs/screenshots/search-results.png
├── .github/workflows/ci.yml
├── docker-compose.yml
├── AUDIT.md                       Full audit trail: what was checked, found, and fixed
├── PYTHON_3_14_NOTES.md            Python 3.14 / Windows dependency update notes
└── README.md
```

## Running it

**Local development (two terminals):**

```bash
# Run from the repository root.
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.lock.txt

# Backend terminal
cd backend
uvicorn app.main:app --reload   # http://localhost:8000; API docs at /docs
```

```bash
# Frontend terminal
cd frontend
npm ci
npm run dev                      # http://localhost:5173
```

The Vite development server proxies `/api` requests to the backend on port 8000.

**Docker Compose:**

```bash
docker compose up --build
# frontend: http://localhost:5173
# backend:  http://localhost:8000/docs
# stop with: docker compose down
```

**Tests and evaluation (from the repository root):**

```bash
source .venv/bin/activate
python -m pytest backend/tests evaluation/test_evaluate.py -q
python evaluation/evaluate.py --k 5
python evaluation/benchmark.py --sizes 50,100,500
```

For frontend type-checking and production build:

```bash
cd frontend
npm ci
npm run build
```

## API reference

```text
POST   /api/documents/upload      multipart file upload (.txt/.md/.pdf)
GET    /api/documents             list all documents
GET    /api/documents/{id}        full document detail (incl. text)
DELETE /api/documents/{id}        remove a document (and its postings)

POST   /api/search                {"query": "...", "ranking": "tfidf"|"bm25",
                                    "top_k": 10, "page": 1,
                                    "bm25_k1": null, "bm25_b": null}
GET    /api/stats                 index-level statistics
POST   /api/index/rebuild         full re-tokenize + rebuild from stored documents
```

## Verification results

Verified locally on 2026-12-19 using Python 3.12.3, the committed Python lock, npm's
lockfile, and Docker Compose:

- **Python:** 88 tests passed, including backend API tests and evaluation-metric tests.
  Pytest reported one `StarletteDeprecationWarning`: Starlette currently falls back to
  `httpx` for `TestClient` and recommends `httpx2`. No tests were skipped.
- **Frontend:** `npm ci` and `npm run build` passed; the build includes the TypeScript
  project check.
- **Containers:** `docker compose up --build` built and started both services. The
  backend health endpoint returned `{"status":"ok"}`; a sample document upload and
  BM25 search returned the expected document; the frontend loaded through Nginx and its
  `/api/health` proxy returned `{"status":"ok"}`.
- **Evaluation:** on the 12-document, 15-query sample set at K=5, both TF-IDF and BM25
  measured Precision@5 `0.307`, Recall@5 `0.967`, F1@5 `0.457`, and MRR `1.000`.
- **Benchmark:** see the table above. These timings are machine-specific, not
  performance guarantees.

The GitHub Actions workflow runs the locked Python test suite and locked frontend build
on pushes and pull requests to `main`. It has not yet run on GitHub; these changes are
currently local. `AUDIT.md` retains details of the earlier offline audit and its
limitations.
