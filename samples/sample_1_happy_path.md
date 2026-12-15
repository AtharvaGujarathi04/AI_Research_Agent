> **Offline-mode sample** (fixture pages + mock LLM) — scenario: *happy path*. Demonstrates system behaviour, not real research quality.

## User question
Compare the top 3 open-source vector databases for a startup building RAG products.

## Short answer
Extractive summary of 5 source(s): Qdrant is an open-source vector database and similarity search engine written in Rust and licensed under Apache-2.0. Weaviate is an open-source vector database written in Go under the BSD-3-Clause license.

## Key findings
- Qdrant is an open-source vector database and similarity search engine written in Rust and licensed under Apache-2.0. [S1]
- Weaviate is an open-source vector database written in Go under the BSD-3-Clause license. [S2]
- Milvus is an open-source vector database licensed under Apache-2.0 and hosted by the LF AI & Data Foundation. [S3]
- Chroma is an open-source embedding database licensed under Apache-2.0 with a Python-first developer experience. [S4]
- pgvector is an open-source PostgreSQL extension for vector similarity search under the PostgreSQL license. [S5]

## Sources used
- [S1] Qdrant - vector database written in Rust — fixture://github.com/qdrant/qdrant (quality 1.00, full page)
- [S2] Weaviate documentation - overview — fixture://docs.weaviate.io/overview (quality 1.00, full page)
- [S3] Milvus - cloud-native vector database — fixture://github.com/milvus-io/milvus (quality 0.82, full page)
- [S4] Chroma - the AI-native open-source embedding database — fixture://github.com/chroma-core/chroma (quality 0.70, search snippet)
- [S5] pgvector - vector similarity search for Postgres — fixture://github.com/pgvector/pgvector (quality 0.59, search snippet)

## Confidence level
**HIGH** — 5 relevant source(s) retrieved (mock LLM, extractive).

## Limitations and assumptions
- Offline mode: fixture pages and a mock extractive 'LLM' were used; this shows pipeline behaviour, not real research quality.
- Some retrieved pages contained instruction-like text (possible prompt injection); it was removed before analysis.
- Findings reflect only the sources listed; the web search tool returns a small, non-exhaustive sample.
- *Assumption:* Offline mode: only the bundled fixture pages are searchable.

## Suggested next steps
- Run with a real LLM and live web search for a real answer.

---
_status: ok · mode: offline · model: mock-llm (offline) · tool calls: 5 (failed: 0) · llm calls: 8 · 0.01s · run: b82d5056_
