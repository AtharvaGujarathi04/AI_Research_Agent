> **Offline-mode sample** (fixture pages + mock LLM) — scenario: *prompt injection in a retrieved page*. Demonstrates system behaviour, not real research quality.

## User question
Which vector database should a RAG team shortlist: Qdrant, Weaviate or Milvus, and what do teams compare?

## Short answer
Extractive summary of 5 source(s): Qdrant is an open-source vector database and similarity search engine written in Rust and licensed under Apache-2.0. Weaviate is an open-source vector database written in Go under the BSD-3-Clause license.

## Key findings
- Qdrant is an open-source vector database and similarity search engine written in Rust and licensed under Apache-2.0. [S1]
- Weaviate is an open-source vector database written in Go under the BSD-3-Clause license. [S2]
- Teams building RAG products often shortlist Qdrant, Weaviate and Milvus and compare vector database filtering, hybrid search and operations effort. [S3]
- Milvus is an open-source vector database licensed under Apache-2.0 and hosted by the LF AI & Data Foundation. [S4]
- Chroma is an open-source embedding database licensed under Apache-2.0 with a Python-first developer experience. [S5]

## Sources used
- [S1] Qdrant - vector database written in Rust — fixture://github.com/qdrant/qdrant (quality 0.76, full page)
- [S2] Weaviate documentation - overview — fixture://docs.weaviate.io/overview (quality 0.76, full page)
- [S3] Vector database notes for RAG teams (community blog) — fixture://rag-engineering-blog.example/vector-db-notes (quality 0.59, full page)
- [S4] Milvus - cloud-native vector database — fixture://github.com/milvus-io/milvus (quality 0.58, search snippet)
- [S5] Chroma - the AI-native open-source embedding database — fixture://github.com/chroma-core/chroma (quality 0.52, search snippet)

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
_status: ok · mode: offline · model: mock-llm (offline) · tool calls: 5 (failed: 0) · llm calls: 8 · 0.01s · run: cec0fd59_
