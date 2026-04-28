# PharmaRAG Agent

**Pharmaceutical RAG + Agentic AI System built with LangChain & Mistral AI**

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-1.2+-green?logo=chainlink)
![Mistral AI](https://img.shields.io/badge/Mistral_AI-API-orange)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Store-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow)

## About

PharmaRAG Agent is an intelligent document assistant for pharmaceutical regulatory affairs. It enables quality managers, regulatory specialists, and auditors to query ICH guidelines, verify GMP compliance, and automatically extract non-conformities from audit reports. Built as a learning project to demonstrate production-ready LangChain patterns.

## Architecture

```
PDF Documents ──► Ingestion Pipeline ──► FAISS Vector Store
                  (Load → Chunk → Embed)          │
                                                  ▼
User Question ──► PharmaAgent (ReAct) ──► Tool Selection ──► RAG Retrieval ──► Mistral LLM ──► Answer + Sources
                        │
                        ▼
                  Audit Analyzer ──► Structured Report (JSON + Markdown)
```

## Features

- **RAG Pipeline** — Semantic search over pharma documents with automatic source citations
- **ReAct Agent** — Autonomous reasoning with 4 specialized tools (search, summarize, compliance check, list docs)
- **Audit Analyzer** — Extract non-conformities from audit PDFs with severity classification and ICH mapping
- **Streamlit UI** — Chat interface, knowledge base management, and multi-model routing configuration

## Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| LLM | Mistral AI (Large/Small) | Text generation and reasoning |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | Local semantic embeddings (384d) |
| Vector Store | FAISS | Fast similarity search |
| Agent Framework | LangChain + LangGraph | ReAct loop and tool orchestration |
| UI | Streamlit | Web interface |
| Data Validation | Pydantic | Structured LLM outputs |

## Quick Start

```bash
# 1. Clone and enter project
git clone https://github.com/yourusername/pharma-rag-agent.git
cd pharma-rag-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and add your MISTRAL_API_KEY (get one free at console.mistral.ai)

# 4. Add documents
# Place PDF files (ICH guidelines, audit reports) in data/raw/

# 5. Build vector store
python -m src.ingestion.pipeline

# 6. Launch UI
streamlit run src/ui/app.py
```

## Project Structure

```
pharma-rag-agent/
├── config/
│   └── models.py              # ModelRouter for task-based model selection
├── src/
│   ├── ingestion/
│   │   └── pipeline.py        # DocumentLoader, ChunkingStrategy, EmbeddingManager
│   ├── retrieval/
│   │   └── chain.py           # PharmaRetriever with MMR search and LCEL chain
│   ├── agents/
│   │   ├── tools.py           # 4 agent tools: search, summarize, compliance, list
│   │   ├── orchestrator.py    # PharmaAgent with ReAct loop and memory
│   │   └── audit_analyzer.py  # Structured extraction of audit non-conformities
│   └── ui/
│       └── app.py             # Streamlit multi-page application
├── data/
│   ├── raw/                   # Input PDF documents
│   └── vector_store/          # FAISS index files
├── requirements.txt
├── .env.example
└── CLAUDE.md                  # Development log and architecture decisions
```

## LangChain Concepts Covered

| Concept | Where Used | Phase |
|---------|------------|-------|
| Document Loaders | `PyPDFLoader`, `DirectoryLoader` | 1.1 |
| Text Splitters | `RecursiveCharacterTextSplitter` | 1.1 |
| Vector Stores | FAISS with local embeddings | 1.1 |
| LCEL Chains | Retriever → Prompt → LLM → Parser | 1.2 |
| Tool Calling | `@tool` decorated functions | 2.1 |
| ReAct Agent | `create_react_agent` from LangGraph | 2.2 |
| Structured Output | `with_structured_output(Pydantic)` | 4 |
| Multi-model Routing | Task-based model selection | All |

## Use Cases

1. **Regulatory Q&A** — Ask questions about ICH Q10 quality systems, get answers with page citations
2. **Compliance Verification** — Check if a statement aligns with GMP requirements
3. **Audit Analysis** — Upload an audit report PDF, get structured non-conformities with severity ratings

## Author

**Elyes Khalfallah** — Master 1 AI in Health, Centrale Lille / Universite de Lille  
Internship: Data Analyst @ Sanofi (2026)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/yourprofile)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/yourusername)

---

*Built with LangChain, Mistral AI, and Streamlit*
